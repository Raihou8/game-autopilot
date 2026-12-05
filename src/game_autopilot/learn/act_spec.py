"""行为克隆的动作空间与观测契约（v3：视觉端到端）。

v2 用 YOLO 实体 + 手写特征，问题是「角色在哪、该往哪走」依赖感知层，
而感知层在角色贴边/被特效遮挡时会失效，导航随之崩溃。

v3 改成**端到端视觉**：模型直接吃连续几帧画面，输出一小段按键状态。
不需要 YOLO、不需要小地图解析、不需要任何手写几何规则 —— 这正是
「引入模型替代手动导航逻辑」应有的形态。

本模块只定义契约，不含模型与 IO：

- 观测：连续 N 帧画面（resize 到固定尺寸，灰度或 RGB）
- 动作：每帧 5 维按键状态 [left, right, up, down, jump]，取值 0/1
- 采样：固定 Hz（默认 10Hz），每步记录一组「同步的画面窗口 + 动作」
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

# 录制契约：按键顺序一经确定就写入数据集与模型元数据，改动等于作废全部数据。
ACTION_KEYS: tuple[str, ...] = ("left", "right", "up", "down", "jump")

# 导航动作空间。白图里 `right` 是主推进方向，`left/up/down` 用于微调找门。
#
# `jump`（space）不在这里，因为它不是导航动作而是 **buff 键**：
# 配置里的 buff 是 `[right, right, space]` / `[up, up, space]`。
# 实测 35 个 space 按住段里 33 个（94%）同时按着方向键，且集中在刚进房间的
# 0~1.5 秒（U 段在 t≈0.0~0.3、R 段紧随 t≈0.4~1.1）——正是开场施放 buff。
#
# 放进导航动作空间有两个害处：
# 1. 模型只能学到"刚进房间就按这个固定序列"这种时间模式，纯粹在背顺序，
#    没有利用视觉；而泛化能力恰恰是我们唯一需要它学的东西。
# 2. buff 与真正的走位微调混在一起，验收时无法区分"会走位"与"会背 buff"。
#
# buff 应该由进房流程按固定节拍施放（见 flows/），不该由导航模型决策。
NAV_KEYS: tuple[str, ...] = ("left", "right", "up", "down")

# buff 键：录制时仍要记录（用于识别开场段），但不进入导航标签。
BUFF_KEY = "jump"

# 主推进键。默认行为是按住它往前跑，其余键负责微调。
FORWARD_KEY = "right"

# 视觉输入尺寸。DNF 客户区 1067x600，取 4:3 附近的 160x96 已足够分辨
# 房间结构、门的位置与角色所在（再小则门柱和角色会糊成一团）。
FRAME_WIDTH = 160
FRAME_HEIGHT = 96

# 连续几帧作为一次观测。单帧无法区分「正在向右移动」和「刚向右跳起」，
# 这类信息只能从时间差分里得到。
HISTORY_FRAMES = 4

# 小地图裁剪尺寸。门滑出屏幕后，唯一的方向信息在这个面板里，
# 所以它作为独立一路原始像素喂给模型，而不是先解析成方向再喂。
MINIMAP_WIDTH = 128
MINIMAP_HEIGHT = 104

# 小地图搜索区（屏幕比例，x/y/w/h）。窗口锚在右上角但会随地图形状伸缩，
# 这里取的是能覆盖最大范围的区域，面板本身在区域内由模型自己定位。
# 与 games/dnf/nav/minimap.py 的 DEFAULT_REGION 一致，配置里可覆盖。
DEFAULT_MINIMAP_REGION: tuple[float, float, float, float] = (
    860 / 1064,
    8 / 600,
    204 / 1064,
    167 / 600,
)

# 采样频率。10Hz 是动作决策的合理粒度：30fps 下的抖动对人手没有意义，
# 反而让动作标签充满噪声。
SAMPLE_HZ = 10


@dataclass(frozen=True)
class ActionSpec:
    """按键状态向量契约。"""

    keys: tuple[str, ...] = ACTION_KEYS

    @property
    def size(self) -> int:
        return len(self.keys)

    def to_dict(self) -> dict:
        return {"keys": list(self.keys), "size": self.size, "encoding": "binary_state"}

    @classmethod
    def from_dict(cls, data: dict) -> "ActionSpec":
        return cls(tuple(data["keys"]))


@dataclass(frozen=True)
class ObservationSpec:
    """视觉观测契约。"""

    width: int = FRAME_WIDTH
    height: int = FRAME_HEIGHT
    history: int = HISTORY_FRAMES
    channels: int = 3
    sample_hz: float = SAMPLE_HZ
    minimap_width: int = MINIMAP_WIDTH
    minimap_height: int = MINIMAP_HEIGHT
    minimap_region: tuple[float, float, float, float] = DEFAULT_MINIMAP_REGION

    @property
    def frame_shape(self) -> tuple[int, int, int]:
        """单帧形状，HWC。"""
        return (self.height, self.width, self.channels)

    @property
    def observation_shape(self) -> tuple[int, int, int, int]:
        """一次观测的形状：[history, H, W, C]。"""
        return (self.history, self.height, self.width, self.channels)

    @property
    def minimap_shape(self) -> tuple[int, int, int]:
        """小地图裁剪形状，HWC。"""
        return (self.minimap_height, self.minimap_width, self.channels)

    def to_dict(self) -> dict:
        return {
            "width": self.width,
            "height": self.height,
            "history": self.history,
            "channels": self.channels,
            "sample_hz": self.sample_hz,
            "minimap_width": self.minimap_width,
            "minimap_height": self.minimap_height,
            "minimap_region": list(self.minimap_region),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ObservationSpec":
        return cls(
            width=int(data["width"]),
            height=int(data["height"]),
            history=int(data["history"]),
            channels=int(data.get("channels", 3)),
            sample_hz=float(data.get("sample_hz", SAMPLE_HZ)),
            minimap_width=int(data.get("minimap_width", MINIMAP_WIDTH)),
            minimap_height=int(data.get("minimap_height", MINIMAP_HEIGHT)),
            minimap_region=tuple(
                float(value)
                for value in data.get("minimap_region", DEFAULT_MINIMAP_REGION)
            ),
        )


@dataclass
class FrameResizer:
    """把任意尺寸的画面缩到契约尺寸。

    训练与推理必须共用这一份实现：缩放方式的微小差异会让模型看到
    "不同的世界"，而这种偏斜不会报错，只表现为模型变笨。
    """

    spec: ObservationSpec
    _cv2: object = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self._cv2 is None:
            import cv2

            self._cv2 = cv2

    def __call__(self, image: np.ndarray) -> np.ndarray:
        cv2 = self._cv2
        height, width = self.spec.height, self.spec.width
        if image is None or getattr(image, "size", 0) == 0:
            return np.zeros((height, width, self.spec.channels), dtype=np.uint8)
        resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        if self.spec.channels == 1:
            return cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)[..., None]
        return resized


@dataclass
class MinimapCropper:
    """从整屏画面裁出小地图区域并缩到契约尺寸。

    这里刻意**不**复用 MinimapParser 的绿色掩码定位：那套定位本身就是
    被替换掉的几何逻辑，而且它解析失败时返回空面板，等于在最需要方向的
    时刻给出黑图。按固定区域裁剪虽然会让面板在画面里偏移几像素，但 CNN
    对这点平移不敏感，代价远小于"偶尔给一张空图"。

    训练与推理必须共用这一份实现（同 FrameResizer）。
    """

    spec: ObservationSpec
    _cv2: object = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self._cv2 is None:
            import cv2

            self._cv2 = cv2

    def rect(self, image: np.ndarray) -> tuple[int, int, int, int]:
        """按屏幕比例算出裁剪矩形 (x, y, w, h)，已裁剪到画面边界内。"""
        height, width = image.shape[:2]
        rx, ry, rw, rh = self.spec.minimap_region
        x = int(round(rx * width))
        y = int(round(ry * height))
        w = int(round(rw * width))
        h = int(round(rh * height))
        x = max(0, min(x, max(0, width - 1)))
        y = max(0, min(y, max(0, height - 1)))
        w = max(1, min(w, width - x))
        h = max(1, min(h, height - y))
        return x, y, w, h

    def __call__(self, image: np.ndarray) -> np.ndarray:
        cv2 = self._cv2
        height, width = self.spec.minimap_height, self.spec.minimap_width
        empty = np.zeros((height, width, self.spec.channels), dtype=np.uint8)
        if image is None or getattr(image, "size", 0) == 0:
            return empty
        x, y, w, h = self.rect(image)
        crop = image[y : y + h, x : x + w]
        if crop.size == 0:
            return empty
        if crop.shape[0] < 2 or crop.shape[1] < 2:
            return empty
        resized = cv2.resize(crop, (width, height), interpolation=cv2.INTER_AREA)
        if self.spec.channels == 1:
            return cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)[..., None]
        return resized


def encode_action(held: Sequence[str], keys: Sequence[str] = ACTION_KEYS) -> np.ndarray:
    """按住键集合 -> 0/1 向量。"""
    held_set = set(held)
    return np.asarray([1.0 if key in held_set else 0.0 for key in keys], dtype=np.float32)


def decode_action(
    values: Sequence[float], keys: Sequence[str] = ACTION_KEYS, threshold: float = 0.5
) -> tuple[str, ...]:
    """0/1 概率 -> 按住键元组。

    每帧独立多标签，不做互斥：右+上必须能同时为真（斜向），
    左+右这类非法组合在按下时由控制器抢断，而不是在解码层丢弃。
    """
    return tuple(key for key, value in zip(keys, values) if float(value) >= threshold)


def normalize_action(values: np.ndarray) -> np.ndarray:
    """动作标准化 = 原样返回。

    0/1 按键状态**绝不能**做 mean/std 归一化：稀有的跳跃键均值接近 0，
    归一化后会被放大成大幅波动，模型学到的是噪声而不是按键意图。
    """
    return np.asarray(values, dtype=np.float32)
