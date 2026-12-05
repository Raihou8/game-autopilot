"""导航演示数据集：读取、按 run_id 切分、构建时序窗口。

数据契约由 `act_recorder` 写出的 room npz 决定：

- `frames`   (N, 96, 160, 3) uint8
- `minimaps` (N, 104, 128, 3) uint8
- `actions`  (N, 5) float32      left/right/up/down/jump 的按住状态
- `timestamps` (N,) float64
- `success` (1,) bool、`room_index` (1,) int、`run_id` (1,) str、`note` (1,) str

三条硬约束，违反任何一条都会让指标虚高而不报错：

1. **窗口不跨房间**。跨房间的窗口是"上一间结尾 + 这一间开头"这种现实中
   不存在的序列，模型学到的动作没有意义。
2. **train/val/test 按 run_id 划分**，不按房间或窗口。同一趟刷图的不同房间
   同时出现在训练集和测试集 = 数据泄漏，测试指标会明显好于真实表现。
3. **窗口头部不足时用首帧填充，并用 padding mask 标出来**。填充帧不是
   真实时间信息，GRU 前向时必须让模型知道哪些位置是假的。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Optional, Sequence

import numpy as np

from .act_spec import ACTION_KEYS, BUFF_KEY, NAV_KEYS, ObservationSpec


# 小地图换格切分的判据。与录制器 act_recorder 保持一致：
# 实测白图一趟约 5~6 间、每间 5~8 秒；阈值 10px + 冷却 1.5 秒切出的
# 房间数与这个结构吻合。
MINIMAP_SPLIT_DISTANCE = 10.0
MINIMAP_SPLIT_COOLDOWN = 1.5
MIN_ROOM_SAMPLES = 8

# 成功头用的房间级标签。只区分"导航失败"和"导航成功"，
# 不把"录制开始时已在房间内"这类截断局算作负样本。
NOTE_DEATH = "死亡"
NOTE_TIMEOUT = "房间超时"
NOTE_ENTERED = "进入下一间"
NOTE_PROMPT = "通关提示"

# 这些 note 表示房间不是被导航策略正常完成/失败的，训练时要区别对待：
# 截断局不提供可靠的"失败了"信号，直接排除出成功头；
# 死亡/超时是真实的导航失败，保留为负样本（困难样本）。
TRUNCATED_NOTES = frozenset({"录制开始时已在房间内", "重新开始", "退出"})


@dataclass
class RoomSample:
    """一个房间的原始序列。"""

    frames: np.ndarray
    minimaps: np.ndarray
    actions: np.ndarray
    timestamps: np.ndarray
    success: bool
    room_index: int
    run_id: str
    note: str
    source: str = ""
    # 开场 buff 段的掩码（True = 该帧属于施放 buff）。
    # 这些帧的"动作"是固定宏，不是导航决策，训练时必须排除出动作损失：
    # 否则模型会去学"刚进房间就按 up+space"这种与画面无关的时间模式。
    buff_mask: Optional[np.ndarray] = None

    def __len__(self) -> int:
        return int(self.actions.shape[0])

    @property
    def outcome(self) -> Optional[float]:
        """成功头的标签；截断局返回 None（不参与该损失）。"""
        if self.note in TRUNCATED_NOTES:
            return None
        return 1.0 if self.success else 0.0


def detect_buff_frames(
    raw_actions: np.ndarray,
    columns: Sequence[str],
    timestamps: np.ndarray,
    window_seconds: float = 2.5,
) -> np.ndarray:
    """标出房间开头的 buff 施放段。

    实测特征（35 个 space 按住段）：
    - 94% 与方向键同时按住；
    - 集中在刚进房间的 0~1.5 秒（U 段 t≈0.0~0.3，R 段紧随 t≈0.4~1.1）。

    这些帧的按键是 `[up,up,space]` / `[right,right,space]` 这种固定宏，
    与画面内容无关。若把它们计入动作损失，模型学到的只是"进房间后按这个
    时间序列"，而不是"看画面决定往哪走"。

    判定：房间开头 `window_seconds` 秒内、按住 buff 键的帧，连同它前后
    少量余量一起标记。只标开头是刻意的——中途出现的 buff 若确实存在，
    那是人的真实决策，不该丢掉。
    """
    if BUFF_KEY not in columns:
        return np.zeros(len(raw_actions), dtype=bool)

    buff_column = list(columns).index(BUFF_KEY)
    pressed = raw_actions[:, buff_column] >= 0.5
    if not pressed.any():
        return np.zeros(len(raw_actions), dtype=bool)

    start_time = float(timestamps[0]) if len(timestamps) else 0.0
    in_window = (timestamps - start_time) <= window_seconds

    mask = pressed & in_window
    # 前后各放宽一点：按住 buff 的同时往往还在点方向键，那几帧同样属于宏。
    padded = mask.copy()
    for shift in (1, 2, 3):
        padded[shift:] |= mask[:-shift]
        padded[:-shift] |= mask[shift:]
    # 只在开头范围内放宽，避免把中途的 buff 也吞掉
    return padded & in_window


def nav_action_slice(columns: Sequence[str]) -> np.ndarray:
    """从文件里的动作列中挑出导航键的下标。

    录制存的是完整按键状态（含 jump），但导航模型只用四个方向键：
    白图没有跳高台/绕柱子，而 `space` 同时是确认键和 buff 组合键，
    让模型学它只有误触风险。

    这里按**名字**取列而不是写死 [0:4]：动作顺序一旦调整，
    写死的切片会静默错位，模型就会把 up 当 right 按。
    """
    index = {name: position for position, name in enumerate(columns)}
    missing = [key for key in NAV_KEYS if key not in index]
    if missing:
        raise SystemExit(
            f"录制里缺少导航键 {missing}；现有列 {list(columns)}"
        )
    return np.asarray([index[key] for key in NAV_KEYS], dtype=np.int64)


def load_rooms(source: Path) -> list[RoomSample]:
    """读取目录下所有 room_*.npz。缺字段的老文件直接跳过并报出。"""
    source = Path(source)
    if not source.is_dir():
        raise SystemExit(f"数据目录不存在：{source}")

    rooms: list[RoomSample] = []
    skipped: list[str] = []
    for path in sorted(source.glob("room_*.npz")):
        with np.load(path, allow_pickle=False) as data:
            required = ("frames", "minimaps", "actions")
            if any(key not in data for key in required):
                skipped.append(f"{path.name}（缺 {'/'.join(required)}）")
                continue
            frames = data["frames"]
            minimaps = data["minimaps"]
            actions = data["actions"]
            if frames.ndim != 4 or minimaps.ndim != 4 or actions.ndim != 2:
                skipped.append(f"{path.name}（维度异常）")
                continue
            if not (len(frames) == len(minimaps) == len(actions)):
                skipped.append(
                    f"{path.name}（帧数不一致 {len(frames)}/{len(minimaps)}/{len(actions)}）"
                )
                continue
            if len(actions) == 0:
                skipped.append(f"{path.name}（空房间）")
                continue
            # 只保留导航键，按名字取列（见 nav_action_slice）
            columns = tuple(ACTION_KEYS)
            if "action_keys" in data:
                columns = tuple(str(name) for name in data["action_keys"])
            if actions.shape[1] != len(columns):
                skipped.append(
                    f"{path.name}（动作列数 {actions.shape[1]} 与键表 "
                    f"{len(columns)} 不一致）"
                )
                continue
            nav_actions = np.asarray(
                actions[:, nav_action_slice(columns)], dtype=np.float32
            )
            timestamps = np.asarray(
                data["timestamps"] if "timestamps" in data else np.arange(len(actions)),
                dtype=np.float64,
            )
            rooms.append(
                RoomSample(
                    frames=np.asarray(frames, dtype=np.uint8),
                    minimaps=np.asarray(minimaps, dtype=np.uint8),
                    actions=nav_actions,
                    timestamps=timestamps,
                    success=bool(data["success"][0]) if "success" in data else False,
                    room_index=int(data["room_index"][0]) if "room_index" in data else 0,
                    run_id=str(data["run_id"][0]) if "run_id" in data else "",
                    note=str(data["note"][0]) if "note" in data else "",
                    source=path.name,
                    buff_mask=detect_buff_frames(actions, columns, timestamps),
                )
            )
    if skipped:
        print(f"跳过 {len(skipped)} 个文件：")
        for item in skipped[:20]:
            print(f"  - {item}")
        if len(skipped) > 20:
            print(f"  ... 另有 {len(skipped) - 20} 个")
    if not rooms:
        raise SystemExit(f"{source} 下没有可用的 room_*.npz")
    return rooms


def assign_run_ids(rooms: Sequence[RoomSample]) -> list[RoomSample]:
    """给没有 run_id 的老数据兜底：用文件名前缀生成伪 run_id。

    没有 run_id 就无法按整趟刷图划分数据集。老数据只能退化成
    "每个房间单独一个 run"，这会让验证指标偏乐观（同一个布局可能
    同时出现在训练和验证里），但比静默泄漏好，且会在报告里标注。
    """
    fixed: list[RoomSample] = []
    for room in rooms:
        if room.run_id:
            fixed.append(room)
            continue
        stem = Path(room.source).stem
        # room_20261122_213400_00003 -> run_20261122_213400_00003
        pseudo = stem.replace("room_", "run_", 1) or f"run_anon_{id(room)}"
        room.run_id = pseudo
        fixed.append(room)
    return fixed


def split_by_run(
    rooms: Sequence[RoomSample],
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 0,
) -> tuple[list[RoomSample], list[RoomSample], list[RoomSample]]:
    """按 run_id 划分 train/val/test。

    划分单位是**整趟刷图**，不是房间、也不是窗口：同一 run 的所有房间
    只会出现在其中一个集合里。按房间划分会让模型在验证集上看到
    同一趟刷图的相邻房间，指标虚高。
    """
    runs = sorted({room.run_id for room in rooms})
    if len(runs) < 3:
        # 不到三趟刷图时无法既分验证又分测试。直接报错，
        # 而不是悄悄退化成按房间划分——那会让指标失去意义。
        raise SystemExit(
            f"只有 {len(runs)} 趟刷图（run_id 去重后），至少需要 3 趟才能划分"
            " train/val/test。请多录几趟完整刷图。"
        )

    rng = np.random.default_rng(seed)
    order = list(runs)
    rng.shuffle(order)

    n_test = max(1, int(round(len(order) * test_ratio)))
    n_val = max(1, int(round(len(order) * val_ratio)))
    if n_test + n_val >= len(order):
        n_test = 1
        n_val = 1
    test_runs = set(order[:n_test])
    val_runs = set(order[n_test : n_test + n_val])
    train_runs = set(order[n_test + n_val :])

    def take(selection: set[str]) -> list[RoomSample]:
        return [room for room in rooms if room.run_id in selection]

    return take(train_runs), take(val_runs), take(test_runs)


def build_windows(
    rooms: Sequence[RoomSample],
    history: int,
    stride: int = 1,
) -> dict[str, np.ndarray]:
    """把一个 run 内的房间序列切成时序窗口。

    `end` 是当前时刻 t，窗口覆盖 `[t-history+1, t]`，标签是 `a_t`（单步），
    不是未来一段动作。

    返回：
    - `frames`   (W, history, H, W, 3) uint8
    - `minimaps` (W, history, h, w, 3) uint8
    - `actions`  (W, history, 5) float32   **过去**的动作，不含当前时刻
    - `labels`   (W, 5) float32            当前时刻动作 a_t
    - `mask`     (W, history) bool          True = 真实帧，False = 填充
    - `room`     (W,) int64                 来源房间下标（用于分组）

    **动作输入必须比图像滞后一帧。**

    曾经把 `actions[start : end+1]`（含 end == t）喂给模型、标签也取
    `actions[end]`，等于把答案直接放进输入：模型只要复制输入的最后一格
    就能拿满分，完全不需要看画面。实测"画面全黑 + 只留动作历史"仍得
    1.000，这正是标签泄漏的特征，而且训练曲线看起来完美。

    正确做法：窗口里的动作是"我在这一刻之前做了什么"，即
    `actions[start-1 : end]`，长度为 history 且整体右移一位。

    房间边界不跨越：每个房间单独生成，窗口起点不早于该房间第一帧。
    """
    history = max(1, int(history))
    stride = max(1, int(stride))

    frame_windows: list[np.ndarray] = []
    minimap_windows: list[np.ndarray] = []
    action_windows: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    room_ids: list[int] = []
    label_valid: list[bool] = []

    action_dim = int(rooms[0].actions.shape[1])

    for room_pos, room in enumerate(rooms):
        total = len(room)
        for end in range(0, total, stride):
            start = end - history + 1
            # 补齐：起点不足时用首帧复制。mask 标出哪几个位置是假的。
            if start < 0:
                pad = -start
                frame_chunk = np.concatenate(
                    [np.repeat(room.frames[:1], pad, axis=0), room.frames[: end + 1]],
                    axis=0,
                )
                map_chunk = np.concatenate(
                    [np.repeat(room.minimaps[:1], pad, axis=0), room.minimaps[: end + 1]],
                    axis=0,
                )
                mask = np.concatenate(
                    [np.zeros(pad, dtype=bool), np.ones(end + 1, dtype=bool)]
                )
            else:
                frame_chunk = room.frames[start : end + 1]
                map_chunk = room.minimaps[start : end + 1]
                mask = np.ones(history, dtype=bool)

            # 动作窗口 = 与图像窗口对齐、但整体左移一格（不含当前时刻）。
            # 第 k 个位置配的是"看这一帧时，我上一步做了什么"。
            action_chunk = np.zeros((history, action_dim), dtype=np.float32)
            for slot in range(history):
                frame_index = start + slot          # 与 frame_chunk[slot] 同一时刻
                prev_index = frame_index - 1        # 该时刻的"上一步"
                if 0 <= prev_index < total:
                    action_chunk[slot] = room.actions[prev_index]
                # prev_index < 0 表示这是房间第一帧，没有上一步动作 -> 全零

            frame_windows.append(frame_chunk)
            minimap_windows.append(map_chunk)
            action_windows.append(action_chunk)
            labels.append(room.actions[end])
            masks.append(mask)
            room_ids.append(room_pos)
            # 该帧是否参与动作损失：开场 buff 段的按键是固定宏，
            # 不是导航决策，不能拿来监督"看画面往哪走"。
            if room.buff_mask is not None and end < len(room.buff_mask):
                label_valid.append(not bool(room.buff_mask[end]))
            else:
                label_valid.append(True)

    if not frame_windows:
        raise SystemExit("窗口为空：所有房间都没有可用的采样")

    return {
        "frames": np.stack(frame_windows).astype(np.uint8),
        "minimaps": np.stack(minimap_windows).astype(np.uint8),
        "actions": np.stack(action_windows).astype(np.float32),
        "labels": np.stack(labels).astype(np.float32),
        "mask": np.stack(masks).astype(bool),
        "label_valid": np.asarray(label_valid, dtype=bool),
        "room": np.asarray(room_ids, dtype=np.int64),
    }


def room_outcomes(rooms: Sequence[RoomSample]) -> np.ndarray:
    """每个房间的成功标签，NaN 表示不参与成功损失（截断局）。"""
    values = []
    for room in rooms:
        outcome = room.outcome
        values.append(np.nan if outcome is None else outcome)
    return np.asarray(values, dtype=np.float32)


def resplit_rooms(rooms: Sequence[RoomSample]) -> list[RoomSample]:
    """用已存的小地图把"整局"重新切成"房间"。

    早一批录制没有房间切分（切分依赖状态机的读条转换，而白图进门不读条），
    每个 npz 实际是一整局。小地图已经存下来了，所以可以离线重切，
    不必重录。

    成功标签沿用原 episode 的：重切出来的中间房间都视为"走到了下一间"，
    最后一间沿用原标签（通常是通关提示或超时）。

    找不到角色标记的片段原样保留为一间，宁可少切也不要凭空造边界。
    """
    result: list[RoomSample] = []
    for room in rooms:
        cells = [_sample_player_cell(m) for m in room.minimaps]
        if all(cell is None for cell in cells):
            room.room_index = len(result)
            result.append(room)
            continue

        # 与录制器一致的判定：位移 >= 10px 且距上次切分 >= 1.5 秒
        bounds = [0]
        base = None
        last_split_at = -1e9
        for index, cell in enumerate(cells):
            if cell is None:
                continue
            if base is None:
                base = cell
                continue
            moved = ((cell[0] - base[0]) ** 2 + (cell[1] - base[1]) ** 2) ** 0.5
            if moved < MINIMAP_SPLIT_DISTANCE:
                continue
            if index < len(room.timestamps):
                now = float(room.timestamps[index])
            else:
                now = index * 0.1
            if now - last_split_at < MINIMAP_SPLIT_COOLDOWN:
                base = cell
                continue
            bounds.append(index)
            last_split_at = now
            base = cell

        if len(bounds) == 1:
            room.room_index = len(result)
            result.append(room)
            continue

        bounds.append(len(room))
        for position in range(len(bounds) - 1):
            start, end = bounds[position], bounds[position + 1]
            if end - start < MIN_ROOM_SAMPLES:
                continue
            last = position == len(bounds) - 2
            result.append(
                RoomSample(
                    frames=room.frames[start:end],
                    minimaps=room.minimaps[start:end],
                    actions=room.actions[start:end],
                    timestamps=room.timestamps[start:end],
                    # 中间房间都是"走到了下一间"；最后一间沿用原标签
                    success=room.success if last else True,
                    room_index=len(result),
                    run_id=room.run_id,
                    note=room.note if last else "进入下一间",
                    source=f"{Path(room.source).stem}#{position}",
                    # 掩码必须跟着一起切：丢掉它会让 buff 帧重新变成"有效标签"，
                    # 训练又回去学开场宏的时间序列，而指标看起来还正常。
                    buff_mask=(
                        room.buff_mask[start:end]
                        if room.buff_mask is not None
                        else None
                    ),
                )
            )
    return result


def _sample_player_cell(minimap: np.ndarray) -> Optional[tuple[int, int]]:
    """定位小地图里的角色标记。与录制器同一份判据。"""
    import cv2

    if minimap is None or getattr(minimap, "size", 0) == 0:
        return None
    hsv = cv2.cvtColor(minimap, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([95, 140, 140]), np.array([125, 255, 255]))
    count, _, stats, centers = cv2.connectedComponentsWithStats(mask, 8)
    best = None
    best_score = 0
    for index in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[index])
        if area < 8 or area > 60 or w > 12 or h > 12:
            continue
        if area > best_score:
            best_score = area
            best = (int(centers[index][0]), int(centers[index][1]))
    return best


def dataset_summary(rooms: Sequence[RoomSample]) -> dict:
    """数据体检：样本量、按键分布、失败构成。用于训练前的合理性检查。"""
    total_frames = sum(len(room) for room in rooms)
    total_seconds = 0.0
    for room in rooms:
        if len(room.timestamps) > 1:
            total_seconds += float(room.timestamps[-1] - room.timestamps[0])

    actions = np.concatenate([room.actions for room in rooms], axis=0)
    per_key = {}
    for index, key in enumerate(NAV_KEYS):
        positives = int((actions[:, index] >= 0.5).sum())
        per_key[key] = {
            "held_frames": positives,
            "ratio": round(positives / max(1, len(actions)), 5),
        }

    buff_frames = sum(
        int(room.buff_mask.sum()) for room in rooms if room.buff_mask is not None
    )
    notes: dict[str, int] = {}
    for room in rooms:
        notes[room.note or "(空)"] = notes.get(room.note or "(空)", 0) + 1

    runs = sorted({room.run_id for room in rooms})
    return {
        "rooms": len(rooms),
        "runs": len(runs),
        "run_ids": runs,
        "frames": total_frames,
        "seconds": round(total_seconds, 1),
        "success_rooms": sum(1 for room in rooms if room.success),
        "failed_rooms": sum(1 for room in rooms if not room.success),
        "truncated_rooms": sum(1 for room in rooms if room.note in TRUNCATED_NOTES),
        "buff_frames": buff_frames,
        "notes": notes,
        "per_key": per_key,
    }


class WindowDataset:
    """训练用数据集。按 run 划分后各自 build_windows。"""

    def __init__(
        self,
        rooms: Sequence[RoomSample],
        history: int = 16,
        stride: int = 1,
    ):
        self.rooms = list(rooms)
        self.history = int(history)
        self.data = build_windows(self.rooms, self.history, stride)
        self.labels = np.asarray(
            [np.nan if room.outcome is None else room.outcome for room in self.rooms],
            dtype=np.float32,
        )

    def __len__(self) -> int:
        return int(self.data["labels"].shape[0])

    def room_label(self, index: int) -> float:
        room = int(self.data["room"][index])
        return float(self.labels[room])

    def batch(self, indices: np.ndarray) -> dict[str, np.ndarray]:
        """按索引取一批。成功标签随批返回，NaN 表示该房间不参与成功损失。"""
        outcomes = np.asarray(
            [self.room_label(int(i)) for i in indices], dtype=np.float32
        )
        return {
            "frames": self.data["frames"][indices],
            "minimaps": self.data["minimaps"][indices],
            "actions": self.data["actions"][indices],
            "labels": self.data["labels"][indices],
            "mask": self.data["mask"][indices],
            "label_valid": self.data["label_valid"][indices],
            "outcome": outcomes,
        }

    def iter_batches(
        self, batch_size: int, shuffle: bool = True, seed: int = 0
    ) -> Iterator[dict[str, np.ndarray]]:
        count = len(self)
        order = np.arange(count)
        if shuffle:
            np.random.default_rng(seed).shuffle(order)
        for start in range(0, count, batch_size):
            yield self.batch(order[start : start + batch_size])


def save_manifest(path: Path, summary: dict, spec: ObservationSpec, history: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "observation": spec.to_dict(),
                "history": history,
                "action_keys": list(ACTION_KEYS),
                "summary": summary,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
