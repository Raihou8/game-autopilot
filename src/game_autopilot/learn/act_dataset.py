"""视觉端到端行为克隆的数据采集（v3）。

与 v2 录制器的根本区别：

- **不再依赖感知**（没有 YOLO、没有小地图解析、没有特征提取）。
  每步只存「画面窗口 + 当时的真实按键状态」，模型自己从画面里学。
- 按**固定频率**采样（默认 10Hz），而不是每帧都记。
  30fps 下相邻帧几乎相同，动作标签还带抖动噪声。
- Episode 边界 = **进入房间 → 进入下一房间**，不是一个副本。
  导航是逐房间的，用整局当样本会让 90% 的帧和「怎么走到门」无关。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional

import numpy as np

from .act_spec import (
    ACTION_KEYS,
    ObservationSpec,
    decode_action,
)


@dataclass
class ActEpisode:
    """一个房间的完整导航过程：进房 → 走到门 → 进下一间。

    `frames` 存的是**单帧**，不是 4 帧窗口。窗口在训练/建库时由 `window()`
    重建：同一帧如果按窗口存会被写 4 遍，磁盘占用直接翻四倍。

    `minimaps` 与 `frames` 一一对应，是同一采样时刻的小地图裁剪。
    门滑出屏幕后方向信息只在小地图里，它必须与画面同步采样，
    所以单独存而不是从画面里再切一遍。
    """

    frames: list[np.ndarray] = field(default_factory=list)
    minimaps: list[np.ndarray] = field(default_factory=list)
    actions: list[np.ndarray] = field(default_factory=list)
    timestamps: list[float] = field(default_factory=list)
    room_index: int = 0
    # 一次完整刷图的标识。`room_index` 只表达顺序，跨 run 会重复；
    # 没有 run_id 就无法按"整趟刷图"划分训练/验证/测试，会把同一趟的
    # 不同房间同时放进训练集和测试集，造成数据泄漏。
    run_id: str = ""
    success: bool = False
    note: str = ""

    def __len__(self) -> int:
        return len(self.actions)

    def to_arrays(self) -> dict[str, np.ndarray]:
        """转成落盘用的数组。

        画面存 uint8：来源就是 uint8，转 float32 会让磁盘占用变成 4 倍，
        而且没有任何信息增益（归一化放到训练时做）。

        `action_keys` 必须随数据落盘：读取端要靠它按名字取列。
        否则只能假设列顺序固定，而顺序一旦变动就会静默错位——
        模型会把 up 当 right 按，且不会报任何错。

        空 episode 必须能落盘：帧数 0 时 np.stack 会抛错，但"这个房间
        一次都没走成"本身是有效信息，只是没到采样点就结束了。
        """
        keys = np.asarray(list(ACTION_KEYS))
        if not self.frames:
            return {
                "frames": np.zeros((0,), dtype=np.uint8),
                "minimaps": np.zeros((0,), dtype=np.uint8),
                "actions": np.zeros((0, len(ACTION_KEYS)), dtype=np.float32),
                "timestamps": np.zeros((0,), dtype=np.float64),
                "success": np.asarray([self.success]),
                "room_index": np.asarray([self.room_index], dtype=np.int64),
                "run_id": np.asarray([self.run_id]),
                "note": np.asarray([self.note]),
                "action_keys": keys,
            }
        return {
            "frames": np.stack(self.frames).astype(np.uint8),
            "minimaps": np.stack(self.minimaps).astype(np.uint8),
            "actions": np.stack(self.actions).astype(np.float32),
            "timestamps": np.asarray(self.timestamps, dtype=np.float64),
            "success": np.asarray([self.success]),
            "room_index": np.asarray([self.room_index], dtype=np.int64),
            "run_id": np.asarray([self.run_id]),
            "note": np.asarray([self.note]),
            "action_keys": keys,
        }

    def window(self, end: int, history: int) -> np.ndarray:
        """取以 end 结尾的 history 帧窗口。

        开头不足 history 帧时用最早一帧补齐，避免维度不一致；
        补齐而不是丢弃，是因为房间刚进门那几帧恰恰最重要
        （要决定往哪个方向走）。
        """
        start = end - history + 1
        if start >= 0:
            chunk = self.frames[start : end + 1]
        else:
            pad = [self.frames[0]] * (-start)
            chunk = pad + self.frames[0 : end + 1]
        return np.stack(chunk)

    def minimap_window(self, end: int, history: int) -> np.ndarray:
        """小地图窗口，补齐规则与 `window()` 一致。"""
        start = end - history + 1
        if start >= 0:
            chunk = self.minimaps[start : end + 1]
        else:
            pad = [self.minimaps[0]] * (-start)
            chunk = pad + self.minimaps[0 : end + 1]
        return np.stack(chunk)


@dataclass
class ActRecorderState:
    """录制过程中的可变状态，独立于文件 IO。"""

    spec: ObservationSpec
    episode: Optional[ActEpisode] = None
    history: list[np.ndarray] = field(default_factory=list)
    minimap_history: list[np.ndarray] = field(default_factory=list)
    last_action: Optional[np.ndarray] = None
    # 上次采样时间与「按下沿」记录：动作是**按住状态**，
    # 跳跃这类键必须能区分「一直按着」和「刚按下」。
    next_sample_at: float = 0.0
    saved: int = 0
    room_index: int = 0

    def start(self, now: float) -> ActEpisode:
        self.episode = ActEpisode(room_index=self.room_index)
        self.next_sample_at = now
        return self.episode

    def stop(self, success: bool, note: str = "") -> Optional[ActEpisode]:
        episode = self.episode
        self.episode = None
        if episode is None:
            return None
        episode.success = success
        episode.note = note
        self.room_index += 1
        return episode

    def should_sample(self, now: float) -> bool:
        return now >= self.next_sample_at

    def mark_sampled(self, now: float) -> None:
        """按固定频率排下一个采样点。

        用「上一采样时刻 + 周期」累加而不是 now + 周期，避免采样率
        随主循环抖动逐渐漂移；落后超过一个周期时直接对齐到 now，
        防止卡顿后连补一堆重复样本。
        """
        period = 1.0 / max(self.spec.sample_hz, 1e-6)
        nxt = self.next_sample_at + period
        if now - nxt > period:
            nxt = now
        self.next_sample_at = nxt

    def push_frame(self, frame: np.ndarray, minimap: np.ndarray) -> None:
        """推入一帧画面及其同步小地图。

        两路必须同一个 `push` 里推进：分开调用时任何一次漏调都会让画面与
        小地图错位，而错位不会报错，只会让模型学到假的因果关系。
        """
        self.history.append(frame)
        self.minimap_history.append(minimap)
        keep = self.spec.history
        if len(self.history) > keep:
            self.history = self.history[-keep:]
        if len(self.minimap_history) > keep:
            self.minimap_history = self.minimap_history[-keep:]

    def observation(self) -> Optional[np.ndarray]:
        """当前观测窗口 [history, H, W, C]；不足时用最早帧补齐。"""
        if not self.history:
            return None
        keep = self.spec.history
        chunk = list(self.history[-keep:])
        while len(chunk) < keep:
            chunk.insert(0, chunk[0])
        return np.stack(chunk)

    def minimap_observation(self) -> Optional[np.ndarray]:
        """当前小地图窗口 [history, H, W, C]，补齐规则同上。"""
        if not self.minimap_history:
            return None
        keep = self.spec.history
        chunk = list(self.minimap_history[-keep:])
        while len(chunk) < keep:
            chunk.insert(0, chunk[0])
        return np.stack(chunk)

    def record(self, held: Iterable[str]) -> None:
        """记录一次采样：动作是当时的按住键集合。

        存单帧而不是窗口：窗口在建库时重建，否则同一帧会被写 history 遍。
        """
        episode = self.episode
        frame = self.history[-1] if self.history else None
        minimap = self.minimap_history[-1] if self.minimap_history else None
        if episode is None or frame is None or minimap is None:
            return
        action = decode_action_state(held)
        episode.frames.append(frame)
        episode.minimaps.append(minimap)
        episode.actions.append(action)
        self.last_action = action


def decode_action_state(held: Iterable[str]) -> np.ndarray:
    """按住键集合 -> 0/1 向量，顺序由 ACTION_KEYS 固定。"""
    held_set = set(held)
    return np.asarray(
        [1.0 if key in held_set else 0.0 for key in ACTION_KEYS], dtype=np.float32
    )


def action_press_edges(
    previous: Optional[np.ndarray], current: np.ndarray
) -> np.ndarray:
    """当前帧的「按下沿」：0→1 的位置为 1。

    控制器必须按状态变化处理按键：一直按着跳跃键时不能再发按下事件，
    否则游戏会收到连续的跳跃触发。这条在推理端同样要用。
    """
    if previous is None:
        return np.asarray(current, dtype=np.float32)
    return np.asarray(
        (current > 0.5) & (previous <= 0.5), dtype=np.float32
    )
