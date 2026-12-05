"""视觉导航演示录制（v3：纯画面 + 小地图 + 按房间切分）。

与 `recorder.py`（v2，特征级）的根本区别：

- **不提取任何特征**。每步只存「游戏画面 + 小地图裁剪 + 当时的按键状态」，
  模型自己从画面里学往哪走。v2 存的 566 维特征依赖 YOLO 和小地图解析，
  而那两样正是要替换掉的几何逻辑。
- **按房间切分 episode**：进房 → 走到门 → 进入下一间。导航是逐房间的，
  拿整局当样本会让绝大部分帧和「怎么走到门」无关。
- **按键记录用「区间并集」而不是瞬时快照**。跳跃这类键的按压通常不到
  100ms，10Hz 采样点很可能整段落在两次采样之间；只记瞬时按住状态会把它
  静默丢掉。入钩子线程里累计本区间按下过的键，采样时并入，才不丢数据。

录制只读屏幕和键盘，不发送任何输入、不修改游戏。
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from ..core.capture.base import create_screen_source
from ..core.capture.window import GameWindow
from ..core.types import Frame
from ..core.vision.base import create_detector
from ..games.dnf.config import DnfConfig
from ..games.dnf.perception import DnfPerception
from ..games.dnf.states import GameState, build_state_machine
from .act_dataset import ActEpisode, ActRecorderState
from .act_spec import (
    ACTION_KEYS,
    FrameResizer,
    MinimapCropper,
    ObservationSpec,
)
from .action_space import VK_NAMES

log = logging.getLogger(__name__)

DEFAULT_OUT = Path("data/nav_demos")

HOTKEY_TOGGLE = "f8"
HOTKEY_DISCARD = "f9"

# 计入 episode 的状态。LOADING 是换房读条，MENU 是通关提示，DEAD 是死亡，
# 三者都表示"本房间的导航已经结束"。
NAV_STATES = frozenset(
    {GameState.PLAYING.value, GameState.COMBAT.value, GameState.TRANSITIONING.value}
)
END_STATES = frozenset(
    {GameState.LOADING.value, GameState.MENU.value, GameState.DEAD.value}
)


def _player_cell(minimap: np.ndarray) -> Optional[tuple[int, int]]:
    """从小地图裁剪里找角色标记的中心。

    角色标记是亮蓝色小箭头。这里只做定位，不做房间分割：目的是判断
    "角色是否换到了另一个格子"，不是解析完整地图布局。

    找不到时返回 None —— 宁可漏切一次，也不要拿错位置当基准，
    那会让后续所有切分都错位。
    """
    import cv2

    if minimap is None or getattr(minimap, "size", 0) == 0:
        return None
    hsv = cv2.cvtColor(minimap, cv2.COLOR_BGR2HSV)
    # 收紧阈值与面积上限：真实的角色箭头只有 3~5px 宽、面积 8~30。
    # 放宽到 200 像素会把技能特效和面板高亮一起收进来，定位到错的位置
    # 会产生大量假的"换格"（实测 26 个房间被切成 284 个）。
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


@dataclass
class RoomBuffer:
    """一个房间的录制缓冲，落盘前不分配大数组。"""

    index: int
    started_at: float
    state: ActRecorderState
    run_id: str = ""
    ended_at: float = 0.0
    success: bool = False
    note: str = ""
    frames: list[np.ndarray] = field(default_factory=list)
    minimaps: list[np.ndarray] = field(default_factory=list)
    actions: list[np.ndarray] = field(default_factory=list)
    timestamps: list[float] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.actions)


class ActDemoRecorder:
    """按房间录制视觉导航演示。"""

    def __init__(
        self,
        core_config,
        game_config: DnfConfig,
        spec: ObservationSpec,
        out_dir: Path = DEFAULT_OUT,
        require_foreground: bool = True,
        max_room_seconds: float = 90.0,
        min_room_frames: int = 5,
    ):
        self.core = core_config
        self.game = game_config
        self.spec = spec
        self.out_dir = Path(out_dir)
        self.require_foreground = require_foreground
        self.max_room_seconds = max(0.0, float(max_room_seconds))
        self.min_room_frames = max(1, int(min_room_frames))

        self.resizer = FrameResizer(spec)
        self.minimap_cropper = MinimapCropper(spec)

        # 规范动作名 -> 实际物理键。动作空间用 left/right/up/down/jump，
        # 但游戏里跳跃是 space，移动键也可能被改；训练/推理都靠这份映射，
        # 不能靠"名字恰好相同"。
        keys = game_config.keys
        move = keys.move
        self.key_map: dict[str, str] = {
            "left": move.left,
            "right": move.right,
            "up": move.up,
            "down": move.down,
            "jump": keys.jump,
        }
        # 物理键 -> 规范动作名（反查，用于把按住的键翻译成动作向量）
        self.physical_to_action = {
            physical: action for action, physical in self.key_map.items()
        }

        self.window = GameWindow(core_config.window.title)
        self.capture = None
        self.detector = None
        self.perception: Optional[DnfPerception] = None
        self.states = build_state_machine(game_config)

        self.room: Optional[RoomBuffer] = None
        self._last_state: Optional[str] = None
        self._saved = 0
        self._dropped = 0
        self._room_index = 0
        self._frame_index = 0
        self._paused = False

        # run_id：一次完整刷图。只在「通关提示/死亡之后重新读条」时开新的，
        # 房间之间切换沿用同一个 run_id。
        self._run_counter = 0
        self._current_run_id: str = ""
        self._pending_new_run = True
        # 小地图换格切分用的状态。冷却取 1.5 秒：实测白图一趟约 5~6 间、
        # 每间 5~8 秒，冷却太短会把一次真实换房切成好几段。
        self._last_player_cell: Optional[tuple[int, int]] = None
        self._last_split_at = 0.0
        self._split_cooldown = 1.5

        # 键盘状态。held 是当前按住，pressed_since_sample 是本采样区间内
        # 按下过的键（钩子线程写，主循环读后清空）。
        self._held: set[str] = set()
        self._pressed_since_sample: set[str] = set()

        self._session_started = time.time()
        self._last_tick_at: Optional[float] = None
        self._slow_ticks = 0

    # ---------- 装配 ----------

    def open(self) -> None:
        if not self.window.find():
            raise RuntimeError(
                f"未找到游戏窗口：{self.core.window.title!r}；"
                "可用 `uv run autopilot --list-windows` 查看标题"
            )
        info = self.window.refresh()
        log.info(
            "窗口 %r，客户区 %dx%d —— 录制期间不要改变窗口尺寸或系统缩放",
            info.title,
            info.client_rect.width,
            info.client_rect.height,
        )
        self.capture = create_screen_source(
            backend=self.core.capture.backend,
            monitor_index=self.core.capture.monitor,
            target_fps=self.core.runtime.target_fps,
        )
        self.detector = create_detector(
            model_configs=self.core.detection.models,
            device=self.core.detection.device,
            backend=self.core.detection.backend,
            cpu_threads=self.core.detection.cpu_threads,
        )
        self.perception = DnfPerception(
            self.detector, self.game, fps=self.core.runtime.target_fps
        )
        self.out_dir.mkdir(parents=True, exist_ok=True)
        log.info(
            "观测契约：画面 %dx%d×%d 帧，小地图 %dx%d，采样 %.0f Hz",
            self.spec.width,
            self.spec.height,
            self.spec.history,
            self.spec.minimap_width,
            self.spec.minimap_height,
            self.spec.sample_hz,
        )
        log.info(
            "动作映射：%s",
            ", ".join(f"{action}={physical}" for action, physical in self.key_map.items()),
        )

    def close(self) -> None:
        self.end_room(success=False, note="退出")
        if self.capture is not None:
            self.capture.close()
        if self.detector is not None:
            self.detector.close()

    def metadata(self) -> dict:
        return {
            "schema": "nav_demo_v3",
            "observation": self.spec.to_dict(),
            "action_keys": list(ACTION_KEYS),
            "key_map": dict(self.key_map),
            "target_fps": self.core.runtime.target_fps,
            "window_title": self.core.window.title,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "episode_unit": "room",
            "note": (
                "每局 = 一个房间（进入房间 → 走到门 → 进入下一间）；"
                "frames 为单帧，窗口在建库时重建"
            ),
        }

    # ---------- 房间 ----------

    def start_room(self, now: float, reason: str = "") -> None:
        if self.room is not None:
            self.end_room(success=False, note="重新开始")
        if self._pending_new_run or not self._current_run_id:
            self._run_counter += 1
            self._current_run_id = f"run_{self._session_stamp()}_{self._run_counter:04d}"
            self._pending_new_run = False
            log.info("开始新的一趟刷图：%s", self._current_run_id)
        state = ActRecorderState(spec=self.spec, room_index=self._room_index)
        state.start(now)
        self.room = RoomBuffer(
            index=self._room_index,
            started_at=now,
            state=state,
            run_id=self._current_run_id,
        )
        # 房间切换时清空画面历史：上一间的最后几帧不能出现在这一间的
        # 观测窗口里，否则模型会看到"上一间结尾 + 这一间开头"这种现实中
        # 不存在的序列（skill: 跨房间窗口是无意义样本）。
        state.history.clear()
        state.minimap_history.clear()
        # 新房间的基准格必须重置：否则新房间第一帧会拿旧房间的格子
        # 做比较，立刻再触发一次换格切分，把房间切碎。
        self._last_player_cell = None
        self._room_index += 1
        log.info("开始录制房间 #%d%s", self.room.index, f"（{reason}）" if reason else "")

    def end_room(self, success: bool, note: str = "") -> Optional[Path]:
        room = self.room
        self.room = None
        if room is None:
            return None
        room.ended_at = time.monotonic()
        room.success = success
        room.note = note

        if len(room) < self.min_room_frames:
            self._dropped += 1
            log.info(
                "房间 #%d 只有 %d 个采样，丢弃（%s）",
                room.index,
                len(room),
                note or "帧数不足",
            )
            return None

        episode = ActEpisode(
            frames=room.frames,
            minimaps=room.minimaps,
            actions=room.actions,
            timestamps=room.timestamps,
            room_index=room.index,
            run_id=room.run_id,
            success=success,
            note=note,
        )
        target = self._episode_path(self._saved)
        np.savez_compressed(target, **episode.to_arrays())
        self._saved += 1

        duration = (
            room.timestamps[-1] - room.timestamps[0] if len(room.timestamps) > 1 else 0.0
        )
        log.info(
            "已保存 %s（%s 房间 #%d，%d 个采样，%.1f 秒，%s）",
            target.name,
            room.run_id or "无 run_id",
            room.index,
            len(room),
            duration,
            "成功" if success else f"未完成：{note or '未知'}",
        )
        self._write_meta()
        return target

    def discard_room(self) -> None:
        if self.room is not None:
            log.info("放弃当前房间（%d 个采样）", len(self.room))
        self.room = None

    def _session_stamp(self) -> str:
        return time.strftime("%Y%m%d_%H%M%S", time.localtime(self._session_started))

    def _episode_path(self, index: int) -> Path:
        base = self.out_dir / f"room_{self._session_stamp()}_{index:05d}"
        target = base.with_suffix(".npz")
        if target.exists():
            for suffix in range(1, 1000):
                candidate = self.out_dir / f"{base.name}_{suffix}.npz"
                if not candidate.exists():
                    return candidate
            raise RuntimeError(f"无法为第 {index} 个房间找到未占用的文件名")
        return target

    def _write_meta(self) -> None:
        meta = self.metadata()
        (self.out_dir / "dataset_meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    # ---------- 键盘 ----------

    def on_key(self, event) -> None:
        """钩子线程回调：只做集合更新，绝不碰 IO。

        `pressed_since_sample` 在采样时被主循环清空，这里只累加；
        快于采样周期的点按因此不会被丢掉。
        """
        name = VK_NAMES.get(event.vk)
        if name is None:
            return
        if event.down:
            if name == HOTKEY_TOGGLE:
                self._paused = not self._paused
                log.info("录制%s", "暂停" if self._paused else "继续")
                return
            if name == HOTKEY_DISCARD:
                self.discard_room()
                return
            self._held.add(name)
            self._pressed_since_sample.add(name)
        else:
            self._held.discard(name)

    def _action_keys(self) -> set[str]:
        """当前应记为"按住"的规范动作名集合。

        瞬时按住 ∪ 本区间按下过 = 不会漏掉短按。区间内按下又松开的键，
        在这一采样点仍记为按住，这是有意的：它表达的是"这一帧人做了这个动作"。
        """
        physical = self._held | self._pressed_since_sample
        return {
            action
            for action in ACTION_KEYS
            if self.key_map.get(action) in physical
        }

    # ---------- 主循环 ----------

    def run(self) -> None:
        period = 1.0 / max(self.spec.sample_hz, 1e-6)
        log.info(
            "录制中：按房间自动切分（%s 暂停/继续，%s 放弃当前房间，Ctrl+C 退出）",
            HOTKEY_TOGGLE.upper(),
            HOTKEY_DISCARD.upper(),
        )
        try:
            while True:
                loop_start = time.perf_counter()
                if self.require_foreground and not self.window.is_foreground():
                    # 失焦时清空按住状态：否则回到前台后会以"一直按着"开局，
                    # 而实际上游戏已经收到过抬起事件。
                    self._held.clear()
                    self._pressed_since_sample.clear()
                    time.sleep(period)
                    continue
                self._tick()
                remaining = period - (time.perf_counter() - loop_start)
                if remaining > 0:
                    time.sleep(remaining)
                else:
                    # 单帧耗时超过采样周期说明感知跟不上；记下来，别让它
                    # 悄悄表现为采样率下降（那会让动作标签的时间轴错位）。
                    self._slow_ticks += 1
                    if self._slow_ticks % 100 == 1:
                        log.warning(
                            "采样超时 %.1f ms（阈值 %.1f ms），已发生 %d 次；"
                            "考虑降 target_fps 或改用 CPU 外的检测后端",
                            -remaining * 1000,
                            period * 1000,
                            self._slow_ticks,
                        )
        except KeyboardInterrupt:
            log.info("收到 Ctrl+C，退出录制")

    def _tick(self) -> None:
        now = time.monotonic()
        try:
            rect = self.window.client_screen_rect()
            image = self.capture.capture_region(rect.as_region())
        except Exception as error:
            log.warning("捕获失败：%s", error)
            return
        if image is None or getattr(image, "size", 0) == 0:
            return

        self._frame_index += 1
        frame = Frame(image=image, index=self._frame_index, captured_at=now)

        try:
            obs = self.perception.observe(frame)
            state = self.states.update(obs).value
        except Exception as error:
            log.warning("感知失败：%s", error)
            return

        self._handle_state(state, now)

        room = self.room
        if room is None or self._paused:
            self._pressed_since_sample.clear()
            return
        if not room.state.should_sample(now):
            return

        small = self.resizer(image)
        minimap = self.minimap_cropper(image)

        # 先判房间边界，再采样。顺序很重要：如果先采样再切分，这一帧会
        # 被记到旧房间里（属于新房间的画面配旧房间的动作序列）。
        self._split_on_minimap(minimap, now)
        room = self.room
        if room is None or self._paused:
            self._pressed_since_sample.clear()
            return

        room.state.push_frame(small, minimap)

        room.frames.append(small)
        room.minimaps.append(minimap)
        room.actions.append(self._action_vector())
        room.timestamps.append(now)
        room.state.mark_sampled(now)
        self._pressed_since_sample.clear()

        if (
            self.max_room_seconds > 0
            and now - room.started_at > self.max_room_seconds
        ):
            self.end_room(success=False, note="房间超时")

    def _action_vector(self) -> np.ndarray:
        held = self._action_keys()
        return np.asarray(
            [1.0 if key in held else 0.0 for key in ACTION_KEYS], dtype=np.float32
        )

    def _handle_state(self, state: str, now: float) -> None:
        """按状态机切分房间。

        **不能只依赖状态机。** 白图进门通常是走进去就换房间、没有读条，
        `TRANSITIONING -> LOADING` 几乎不触发；而那个转换还依赖 YOLO 检到门
        —— 正是这套要被替换掉的几何逻辑。实测结果是 24 趟刷图只切出 26 个
        房间、每趟 1 个 27 秒的"房间"，实际里面经过了 4~5 间。

        所以切分有两个来源：
        1. 状态机（读条 / 通关提示 / 死亡）：这是准确的强信号；
        2. 小地图上的角色格位移：白图换房的直接证据，不依赖门检测。

        两者都触发时只切一次（用 `_last_split_at` 冷却）。
        """
        previous = self._last_state
        self._last_state = state
        if self._paused:
            return
        if previous == state:
            return

        if state in END_STATES and self.room is not None:
            if state == GameState.DEAD.value:
                self.end_room(success=False, note="死亡")
            elif state == GameState.MENU.value:
                self.end_room(success=True, note="通关提示")
            else:
                # LOADING：只有从 TRANSITIONING 进来才是"踩门成功"。
                # 从 MENU/DEAD 进来的 LOADING 是重开一局，不该记成功。
                success = previous == GameState.TRANSITIONING.value
                self.end_room(
                    success=success, note="进入下一间" if success else "重新加载"
                )
            return

        if state == GameState.LOADING.value:
            # 从 MENU/DEAD 进 LOADING = 这一趟刷图结束、下一趟开始。
            # 从 TRANSITIONING 进 LOADING 只是换房间，run_id 不变。
            self._handle_loading(previous)

        if state in NAV_STATES and self.room is None:
            if previous == GameState.LOADING.value:
                self.start_room(now, reason="进入新房间")
            elif previous is None:
                # 工具是在房间中途启动的：这一间不完整，但仍可录，
                # 因为观测窗口会在头几帧用自身补齐。
                self.start_room(now, reason="录制开始时已在房间内")

    def _handle_loading(self, previous: Optional[str]) -> None:
        """标记「下一趟刷图已经开始」。

        从 MENU（通关提示）或 DEAD 进入读条，说明上一趟刷图结束，
        接下来加载的是新一趟；而 TRANSITIONING -> LOADING 只是同一趟
        里换房间，run_id 必须保持不变。
        """
        if previous in (GameState.MENU.value, GameState.DEAD.value):
            self._pending_new_run = True

    def _split_on_minimap(self, minimap: np.ndarray, now: float) -> None:
        """用「角色在小地图上的格子是否跨格」切分房间。

        白图换房不读条，状态机给不出边界。小地图上的角色标记每换一间房
        就会跨到一个新格子，这是**不依赖门检测**的直接证据。

        判定规则：
        - 角色标记从某个格子跳到另一个格子（位移超过格距阈值）；
        - 且距上次切分超过冷却时间（避免格内抖动误切）。

        找不到角色标记时不做任何判断：宁可漏切（训练时窗口内混两间），
        也不要误切（把一间房切成两段，动作序列被腰斩）。
        """
        if self.room is None:
            return
        cell = _player_cell(minimap)
        if cell is None:
            return

        if self._last_player_cell is None:
            self._last_player_cell = cell
            return

        moved = ((cell[0] - self._last_player_cell[0]) ** 2
                 + (cell[1] - self._last_player_cell[1]) ** 2) ** 0.5
        # 阈值取 10px：小地图 128x104 上格距约 12~20px，格内抖动只有 1~3px。
        # 10px 明显大于抖动、又小于格距，实测切分后每趟约 5.5 间，
        # 与白图实际结构（5~6 间，含 BOSS 房和奖励房）吻合。
        if moved < 10.0:
            return
        if now - self._last_split_at < self._split_cooldown:
            # 冷却窗口内的位移当作格内抖动，不切分，但更新基准点
            self._last_player_cell = cell
            return

        self._last_split_at = now
        self._last_player_cell = cell
        log.info("小地图换格 (Δ=%.1fpx)，切分房间", moved)
        self.end_room(success=True, note="小地图换格")
        self.start_room(now, reason="小地图换格")

    def summary(self) -> dict:
        return {
            "saved_rooms": self._saved,
            "dropped_rooms": self._dropped,
            "action_space": list(ACTION_KEYS),
            "observation": self.spec.to_dict(),
            "out_dir": str(self.out_dir),
        }


def main(argv: list[str] | None = None) -> int:
    from ..app.config_loader import load_config

    parser = argparse.ArgumentParser(
        description="录制视觉导航演示（画面 + 小地图 + 按键，按房间切分）"
    )
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--config", "-c", default=None)
    parser.add_argument("--profile", default=None, help="硬件档（high / cpu）")
    parser.add_argument(
        "--mode",
        default=None,
        choices=("abyss", "white_map"),
        help="副本模式；白图导航演示用 white_map",
    )
    parser.add_argument(
        "--white-map", default=None, choices=("doors", "rooms"), help="白图导航方式"
    )
    parser.add_argument(
        "--allow-background", action="store_true", help="不要求游戏窗口在前台"
    )
    parser.add_argument(
        "--sample-hz", type=float, default=None, help="采样频率（默认取契约的 10Hz）"
    )
    parser.add_argument(
        "--minimap-panel",
        action="store_true",
        help="只裁小地图面板区域（默认用固定校准区，见 act_spec.DEFAULT_MINIMAP_REGION）",
    )
    parser.add_argument(
        "--max-room-seconds", type=float, default=90.0, help="单个房间最长录制秒数"
    )
    params = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    explicit = Path(params.config) if params.config else None
    temporary: Optional[Path] = None
    if params.mode or params.white_map:
        temporary = _write_overrides(params)
        explicit = temporary
    profile_path = _profile_path(params.profile)
    try:
        loaded = load_config(explicit=explicit, profile=profile_path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    log.info(
        "录制配置：profile=%s 模式=%s 白图导航=%s",
        params.profile or "配置默认",
        loaded.game.dungeon.mode.value,
        loaded.game.white_map.navigation,
    )
    if loaded.game.dungeon.mode.value != "white_map":
        log.warning(
            "当前副本模式是 %s；要录白图导航演示请加 --mode white_map --white-map doors",
            loaded.game.dungeon.mode.value,
        )

    spec = ObservationSpec(
        sample_hz=params.sample_hz or ObservationSpec().sample_hz,
        minimap_region=(
            _minimap_region(loaded.game)
            if params.minimap_panel
            else ObservationSpec().minimap_region
        ),
    )

    recorder = ActDemoRecorder(
        loaded.core,
        loaded.game,
        spec,
        out_dir=Path(params.out),
        require_foreground=not params.allow_background,
        max_room_seconds=params.max_room_seconds,
    )
    recorder.open()

    from .keyboard_hook import KeyboardRecorder

    keyboard = KeyboardRecorder(on_event=recorder.on_key)
    keyboard.start()
    log.info("键盘钩子已启动（已过滤注入事件）")
    try:
        recorder.run()
    finally:
        keyboard.stop()
        recorder.close()
        log.info("录制结束：%s", json.dumps(recorder.summary(), ensure_ascii=False))
    return 0


def _minimap_region(game: DnfConfig) -> tuple[float, float, float, float]:
    """用配置里的小地图搜索区作为裁剪区；未配置时用契约默认值。"""
    region = getattr(game.white_map.minimap, "region", None)
    if not region:
        return ObservationSpec().minimap_region
    values = tuple(float(value) for value in region)
    if len(values) != 4:
        raise SystemExit("white_map.minimap.region 必须是 4 个比例值")
    return values  # type: ignore[return-value]


def _write_overrides(params) -> Path:
    """把 --mode / --white-map 写成临时覆盖文件，不改仓库里的配置。

    直接改 config/games/dnf/default.yaml 会让「录制用的模式」和
    「跑图用的模式」互相污染，而两者经常不一样。
    """
    import tempfile

    import yaml

    game: dict = {}
    if params.mode:
        game["dungeon"] = {"mode": params.mode}
    if params.white_map:
        white_map = game.setdefault("white_map", {})
        white_map["navigation"] = params.white_map

    handle = tempfile.NamedTemporaryFile(
        "w", suffix=".yaml", delete=False, encoding="utf-8"
    )
    with handle:
        yaml.safe_dump({"dnf": game}, handle, allow_unicode=True)
    return Path(handle.name)


def _profile_path(name: Optional[str]) -> Optional[Path]:
    if not name:
        return None
    from ..app.config_loader import project_root

    root = project_root()
    path = root / "config" / "profiles" / f"{name}.yaml"
    if not path.is_file():
        available = sorted(
            item.stem for item in (root / "config" / "profiles").glob("*.yaml")
        )
        raise SystemExit(
            f"未知档位 {name!r}；可用档位：{', '.join(available) or '（无）'}"
        )
    return path


if __name__ == "__main__":
    sys.exit(main())
