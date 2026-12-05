"""特征契约：录制与推理共用同一提取器。

两边必须走这一份代码，否则特征偏斜会让离线指标看起来正常、线上行为崩掉。
输出是定长 float32 向量 + 同序字段名，字段名和版本号只在建库时写进 metadata 做校验。

v2 相对 v1 的改动（改这些等于换数据集格式）：

- 小地图坐标统一到同一坐标空间。v1 里 `rooms` 是面板局部坐标、`player` 是屏幕坐标，
  两者相减后再除以屏幕宽度，输出恒为「面板在屏幕上的位置」，整条通道实际是死的。
- 小地图增加目标房间的相对偏移（`minimap_target_dx/dy`），按面板宽高归一化。
  这是门滑出屏幕后唯一的全局指引；白图房间随机，不能用房间编号记忆路线。
- 增加可走区域网格 `scene_walkable` 与亮度网格 `scene_gray`。
  随机版式下没有「房间编号」可以条件化，模型只能看当前帧的空间结构。
- 增加航位推算通道。小地图上的蓝色小人只标记当前房间、不提供格内位置，
  所以「我在本房间走了多远」只能由自己发出的移动键积分得到。
- `room_elapsed_norm` 改为内部房间计时，不再用调用方传进来的帧号。
  v1 录制从 0 计数、推理用运行时全局帧号，跑满两分钟后该通道恒为 1.0。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Optional, Sequence

import numpy as np

from ..core.observation import Entity, EntityRole, Observation, edge_gap
from ..games.dnf.perception import UiFlag

# 特征契约版本。字段顺序或语义变化时必须递增，加载时会与模型元数据比对。
FEATURE_VERSION = 2

# 训练和推理都必须使用完全相同的顺序
UI_FLAGS: tuple[str, ...] = tuple(flag.value for flag in UiFlag)

# 与 games/dnf/states.py 的 GameState 对应
STATES: tuple[str, ...] = (
    "loading",
    "playing",
    "combat",
    "transitioning",
    "menu",
    "card_flip",
    "stuck_recovery",
    "dead",
)

DIRECTION_SLOTS: tuple[str, ...] = ("left", "right", "up", "down")

# 移动轴的类别编码。训练端（生成标签）和推理端（解出按键）必须共用这三个值：
# 两边各写一份字面量时曾经写成相反的方向，模型想按左键、实际按右键，
# 而且不会报错——只是走错方向。
AXIS_NONE = 0
AXIS_NEGATIVE = 1  # x 轴 = 左，y 轴 = 上
AXIS_POSITIVE = 2  # x 轴 = 右，y 轴 = 下
AXIS_CLASSES = 3

ENEMY_SLOTS = 6
PICKUP_SLOTS = 2
MINIMAP_ROOM_SLOTS = 4

# 房间切换判定用的状态：进入这些状态时重置房间计时与航位推算
ROOM_RESET_STATES = frozenset({"loading", "menu", "card_flip", "dead"})

# 航位推算的归一化尺度（秒）：按移动键按住时长积分，不依赖像素速度
MOTION_SCALE_SECONDS = 5.0
ROOM_ELAPSED_SCALE_SECONDS = 30.0
DIR_HOLD_SCALE_SECONDS = 2.0


@dataclass
class FeatureSpec:
    """决定向量长度的全部可调项；改这里等于改动数据集格式。"""

    max_enemies: int = ENEMY_SLOTS
    max_pickups: int = PICKUP_SLOTS
    ability_count: int = 0
    use_minimap: bool = False
    minimap_rooms: int = MINIMAP_ROOM_SLOTS
    use_scene: bool = True
    scene_cols: int = 24
    scene_rows: int = 9
    scene_top_ratio: float = 0.12
    scene_bottom_ratio: float = 0.22
    move_keys: tuple[str, str, str, str] = ("left", "right", "up", "down")

    def names(self) -> tuple[str, ...]:
        names: list[str] = []
        names += ["player_missing", "player_x", "player_y", "player_w", "player_h"]
        for slot in range(self.max_enemies):
            prefix = f"enemy{slot}"
            names += [
                f"{prefix}_present",
                f"{prefix}_rel_x",
                f"{prefix}_rel_y",
                f"{prefix}_gap_x",
                f"{prefix}_gap_y",
                f"{prefix}_w",
                f"{prefix}_h",
                f"{prefix}_conf",
                f"{prefix}_is_boss",
                f"{prefix}_is_elite",
            ]
        for slot in range(self.max_pickups):
            prefix = f"pickup{slot}"
            names += [
                f"{prefix}_present",
                f"{prefix}_rel_x",
                f"{prefix}_rel_y",
                f"{prefix}_is_coin",
            ]
        names += ["door_present", "door_rel_x", "door_rel_y", "door_gap_x", "door_gap_y"]
        names += [f"ui_{flag}" for flag in UI_FLAGS]
        names += [f"state_{state}" for state in STATES]
        names += ["enemy_count_norm", "room_elapsed_norm"]
        names += [f"cooldown_{i}" for i in range(self.ability_count)]
        if self.use_minimap:
            names += [f"minimap_dir_{name}" for name in DIRECTION_SLOTS]
            names += ["minimap_valid", "minimap_question_present", "minimap_boss_present"]
            for slot in range(self.minimap_rooms):
                names += [f"minimap_room{slot}_dx", f"minimap_room{slot}_dy"]
            names += ["minimap_room_count_norm", "minimap_question_score"]
            names += ["minimap_target_dx", "minimap_target_dy", "minimap_target_is_question"]
            names += ["minimap_panel_w_norm", "minimap_panel_h_norm"]
        if self.use_scene:
            for row in range(self.scene_rows):
                names += [f"scene_gray_{row}_{col}" for col in range(self.scene_cols)]
            for row in range(self.scene_rows):
                names += [f"scene_walk_{row}_{col}" for col in range(self.scene_cols)]
        names += [
            "motion_x",
            "motion_y",
            "motion_axis_x",
            "motion_axis_y",
            "motion_hold_norm",
            "motion_dir_hold_norm",
        ]
        return tuple(names)

    @property
    def size(self) -> int:
        return len(self.names())

    def to_dict(self) -> dict:
        return {
            "version": FEATURE_VERSION,
            "max_enemies": self.max_enemies,
            "max_pickups": self.max_pickups,
            "ability_count": self.ability_count,
            "use_minimap": self.use_minimap,
            "minimap_rooms": self.minimap_rooms,
            "use_scene": self.use_scene,
            "scene_cols": self.scene_cols,
            "scene_rows": self.scene_rows,
        }


@dataclass
class CooldownTracker:
    """技能剩余冷却，归一化到 [0,1]：1 = 刚放完，0 = 可用。

    冷却必须作为模型输入，而不是靠外部 AbilityQueue 拦截；
    否则模型永远学不会"这个技能还在转、该换一个"。

    录制端和推理端都必须 mark + advance，顺序也要一致：
    先 mark 本帧新按下的技能键，再 advance，最后 normalized()。
    """

    cooldowns: Sequence[float] = field(default_factory=tuple)
    _last_used: list[float] = field(default_factory=list)
    _clock: float = 0.0

    def __post_init__(self) -> None:
        if not self._last_used:
            self._last_used = [float("-inf")] * len(self.cooldowns)

    def mark(self, index: int, now: float) -> None:
        if 0 <= index < len(self._last_used):
            self._last_used[index] = float(now)

    def mark_key(self, key: str, now: float, ability_keys: Sequence[str]) -> None:
        """按技能键反查通道并标记得更省事：调用方不用自己维护下标。"""
        try:
            index = list(ability_keys).index(key)
        except ValueError:
            return
        self.mark(index, now)

    def advance(self, now: float) -> None:
        self._clock = float(now)

    def normalized(self) -> list[float]:
        values: list[float] = []
        for cooldown, last in zip(self.cooldowns, self._last_used):
            if cooldown <= 0:
                values.append(0.0)
                continue
            remaining = max(0.0, cooldown - (self._clock - last))
            values.append(min(1.0, remaining / cooldown))
        return values


@dataclass
class MotionTracker:
    """航位推算：把「我按了多久移动键」积分成本房间内的位移代理。

    小地图上的蓝色小人只标记当前房间，给不出格内位置；角色被技能栏挡住时
    YOLO 也看不到自己。倒过来积分自己发出的移动键，是唯一始终可得的
    「我在本房间走了多远」的来源。单位是秒（等价于给定速度下的像素），
    不依赖具体移速，所以换角色也不用改。

    录制端用人工按下的键喂它，推理端用策略自己按下的键喂它，语义一致。
    """

    move_keys: tuple[str, str, str, str] = ("left", "right", "up", "down")
    max_seconds: float = MOTION_SCALE_SECONDS
    _x: float = 0.0
    _y: float = 0.0
    _last: Optional[float] = None
    _axis_x: float = 0.0
    _axis_y: float = 0.0
    _hold_ema: float = 0.0
    _dir: Optional[str] = None
    _dir_since: Optional[float] = None

    def reset(self) -> None:
        self._x = 0.0
        self._y = 0.0
        self._last = None
        self._axis_x = 0.0
        self._axis_y = 0.0
        self._hold_ema = 0.0
        self._dir = None
        self._dir_since = None

    def _axes(self, held: Iterable[str]) -> tuple[float, float]:
        keys = set(held)
        left, right, up, down = self.move_keys
        x = (1.0 if right in keys else 0.0) - (1.0 if left in keys else 0.0)
        y = (1.0 if down in keys else 0.0) - (1.0 if up in keys else 0.0)
        return x, y

    def update(self, now: Optional[float], held: Iterable[str]) -> None:
        x, y = self._axes(held)
        self._axis_x, self._axis_y = x, y

        if now is None:
            return
        dt = 0.0 if self._last is None else max(0.0, float(now) - self._last)
        # 单帧间隔上限：暂停/掉帧后不要一次性积一大段
        dt = min(dt, 0.2)
        self._last = float(now)

        self._x = _clamp(self._x + dt * x, -self.max_seconds, self.max_seconds)
        self._y = _clamp(self._y + dt * y, -self.max_seconds, self.max_seconds)

        moving = 1.0 if (x or y) else 0.0
        self._hold_ema = 0.9 * self._hold_ema + 0.1 * moving

        direction = self._dominant(x, y)
        if direction != self._dir:
            self._dir = direction
            self._dir_since = float(now)

    def _dominant(self, x: float, y: float) -> Optional[str]:
        left, right, up, down = self.move_keys
        if x and y:
            return f"{right if x > 0 else left}+{down if y > 0 else up}"
        if x:
            return right if x > 0 else left
        if y:
            return down if y > 0 else up
        return None

    def values(self, now: Optional[float]) -> tuple[float, ...]:
        hold = 0.0
        if self._dir_since is not None and now is not None:
            hold = min(1.0, max(0.0, (float(now) - self._dir_since) / DIR_HOLD_SCALE_SECONDS))
        scale = max(self.max_seconds, 1e-6)
        return (
            self._x / scale,
            self._y / scale,
            self._axis_x,
            self._axis_y,
            self._hold_ema,
            hold,
        )


def _clamp(value: float, low: float, high: float) -> float:
    return low if value < low else high if value > high else value


def scene_channels(
    image, spec: FeatureSpec
) -> tuple[np.ndarray, np.ndarray]:
    """把游戏区降采样成亮度网格和可走网格。

    游戏区按 `scene_top_ratio` / `scene_bottom_ratio` 裁掉顶部 HUD 与底部技能栏。
    两路都是固定长度的定长向量：

    - 亮度：除以本帧均值，只保留相对结构，跨副本的明暗差异不会污染特征
    - 可走：Canny 边缘密度取反。柱子/墙/门柱边缘密集 → 接近 0；
      平整地面边缘稀疏 → 接近 1
    """
    rows, cols = spec.scene_rows, spec.scene_cols
    empty_gray = np.zeros(rows * cols, dtype=np.float32)
    empty_walk = np.zeros(rows * cols, dtype=np.float32)
    if image is None or getattr(image, "size", 0) == 0 or rows <= 0 or cols <= 0:
        return empty_gray, empty_walk

    import cv2

    height, width = image.shape[:2]
    top = int(max(0.0, min(0.5, spec.scene_top_ratio)) * height)
    bottom = height - int(max(0.0, min(0.5, spec.scene_bottom_ratio)) * height)
    if bottom - top < 8 or width < 8:
        return empty_gray, empty_walk

    crop = image[top:bottom, :]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    mean = float(gray.mean())
    if mean < 1.0:
        mean = 1.0
    bright = np.clip(gray.astype(np.float32) / mean, 0.0, 2.0) / 2.0
    bright_small = cv2.resize(bright, (cols, rows), interpolation=cv2.INTER_AREA)

    edges = cv2.Canny(gray, 60, 160)
    edge_small = cv2.resize(
        edges.astype(np.float32) / 255.0, (cols, rows), interpolation=cv2.INTER_AREA
    )
    walkable = 1.0 - np.clip(edge_small * 2.5, 0.0, 1.0)

    return (
        np.asarray(bright_small, dtype=np.float32).reshape(-1),
        np.asarray(walkable, dtype=np.float32).reshape(-1),
    )


class FeatureExtractor:
    def __init__(self, spec: FeatureSpec):
        self.spec = spec
        self._names = spec.names()
        if len(self._names) != len(set(self._names)):
            raise ValueError("特征字段名重复")
        self.motion = MotionTracker(move_keys=spec.move_keys)
        self._room_started: Optional[float] = None
        self._last_state: Optional[str] = None

    @property
    def names(self) -> tuple[str, ...]:
        return self._names

    @property
    def size(self) -> int:
        return len(self._names)

    def reset(self) -> None:
        self.motion.reset()
        self._room_started = None
        self._last_state = None

    def extract(
        self,
        obs: Observation,
        state: str,
        *,
        image=None,
        cooldowns: Sequence[float] | None = None,
        held_keys: Iterable[str] = (),
        now: float | None = None,
    ) -> np.ndarray:
        width, height = obs.screen
        width = max(int(width), 1)
        height = max(int(height), 1)
        origin = obs.player_point()
        values: list[float] = []

        player = obs.player
        values.append(0.0 if player is not None else 1.0)
        if player is not None:
            values += [
                player.center[0] / width,
                player.center[1] / height,
                player.width / width,
                player.height / height,
            ]
        else:
            values += [0.5, 0.5, 0.0, 0.0]

        enemies = sorted(
            obs.of(EntityRole.ENEMY),
            key=lambda entity: _distance(entity.center, origin),
        )[: self.spec.max_enemies]
        for slot in range(self.spec.max_enemies):
            if slot < len(enemies):
                values += self._enemy_features(enemies[slot], origin, width, height)
            else:
                values += [0.0] * 10

        pickups = sorted(
            obs.of(EntityRole.PICKUP),
            key=lambda entity: _distance(entity.center, origin),
        )[: self.spec.max_pickups]
        for slot in range(self.spec.max_pickups):
            if slot < len(pickups):
                entity = pickups[slot]
                values += [
                    1.0,
                    (entity.center[0] - origin[0]) / width,
                    (entity.center[1] - origin[1]) / height,
                    1.0 if entity.label == "coin" else 0.0,
                ]
            else:
                values += [0.0] * 4

        exits = obs.of(EntityRole.EXIT)
        if exits:
            door = min(exits, key=lambda entity: _distance(entity.center, origin))
            gap_x, gap_y = edge_gap(origin, door)
            values += [
                1.0,
                (door.center[0] - origin[0]) / width,
                (door.center[1] - origin[1]) / height,
                gap_x / width,
                gap_y / height,
            ]
        else:
            values += [0.0] * 5

        values += [1.0 if flag in obs.ui else 0.0 for flag in UI_FLAGS]

        values += [1.0 if state == name else 0.0 for name in STATES]

        values.append(min(1.0, len(obs.of(EntityRole.ENEMY)) / 8.0))
        values.append(self._room_elapsed(state, now))

        if self.spec.ability_count:
            cooldown_values = list(cooldowns or [])
            if len(cooldown_values) < self.spec.ability_count:
                cooldown_values += [0.0] * (
                    self.spec.ability_count - len(cooldown_values)
                )
            values += cooldown_values[: self.spec.ability_count]

        if self.spec.use_minimap:
            values += self._minimap_features(
                obs.signals.get("minimap"), width, height
            )

        if self.spec.use_scene:
            bright, walkable = scene_channels(image, self.spec)
            values += bright.tolist()
            values += walkable.tolist()

        self.motion.update(now, held_keys)
        values += list(self.motion.values(now))

        array = np.asarray(values, dtype=np.float32)
        if array.shape[0] != self.size:
            raise ValueError(
                f"特征长度不一致：得到 {array.shape[0]}，期望 {self.size}"
            )
        return array

    def _room_elapsed(self, state: str, now: Optional[float]) -> float:
        """本房间已经过的时间。内部计时，不受调用方帧号语义影响。

        v1 用的是调用方传进来的帧号：录制每局从 0 开始，推理用运行时全局帧号，
        跑满两分钟后该通道恒为 1.0，特征偏斜但不报错。
        """
        if now is None:
            return 0.0
        if state != self._last_state:
            self._last_state = state
            if state in ROOM_RESET_STATES or self._room_started is None:
                self._room_started = float(now)
                self.motion.reset()
        if self._room_started is None:
            self._room_started = float(now)
        elapsed = max(0.0, float(now) - self._room_started)
        return min(1.0, elapsed / ROOM_ELAPSED_SCALE_SECONDS)

    @staticmethod
    def _enemy_features(
        entity: Entity, origin: tuple[int, int], width: int, height: int
    ) -> list[float]:
        gap_x, gap_y = edge_gap(origin, entity)
        return [
            1.0,
            (entity.center[0] - origin[0]) / width,
            (entity.center[1] - origin[1]) / height,
            gap_x / width,
            gap_y / height,
            entity.width / width,
            entity.height / height,
            entity.confidence,
            1.0 if entity.label in ("boss", "boss_normal", "boss_minimap") else 0.0,
            1.0 if entity.label == "elite" else 0.0,
        ]

    def _minimap_features(self, minimap, width: int, height: int) -> list[float]:
        """小地图通道。坐标统一用面板尺寸归一化。

        `MinimapState` 里 `player` / `question` / `boss` / `rooms` 都是屏幕坐标，
        相互相减后就与屏幕尺寸无关了；再用面板宽高归一化，得到的是
        「目标在第几个房间格」这种与分辨率无关的量。
        """
        values: list[float] = []
        direction = getattr(minimap, "next_direction", None) if minimap else None
        values += [1.0 if direction == name else 0.0 for name in DIRECTION_SLOTS]

        valid = bool(getattr(minimap, "valid", False)) if minimap else False
        question = getattr(minimap, "question", None) if minimap else None
        boss = getattr(minimap, "boss", None) if minimap else None
        values.append(1.0 if valid else 0.0)
        values.append(1.0 if question else 0.0)
        values.append(1.0 if boss else 0.0)

        anchor = getattr(minimap, "player", None) if minimap else None
        rooms = list(getattr(minimap, "rooms", ()) or ()) if minimap else []
        if anchor is not None:
            rooms = sorted(rooms, key=lambda cell: _distance(cell, anchor))

        panel = getattr(minimap, "panel", (0, 0, 0, 0)) if minimap else (0, 0, 0, 0)
        panel_w = max(int(panel[2]) if len(panel) > 2 else 0, 1)
        panel_h = max(int(panel[3]) if len(panel) > 3 else 0, 1)

        for slot in range(self.spec.minimap_rooms):
            if slot < len(rooms) and anchor is not None:
                values += [
                    (rooms[slot][0] - anchor[0]) / panel_w,
                    (rooms[slot][1] - anchor[1]) / panel_h,
                ]
            else:
                values += [0.0, 0.0]

        values.append(min(1.0, len(rooms) / 12.0))
        values.append(float(getattr(minimap, "question_score", 0.0)) if minimap else 0.0)

        # 目标房间：问号优先，问号不可用时退回 BOSS 房间。
        # 门滑出屏幕后这是唯一的全局指引，所以单独给出，且明确标注来源。
        target = question or boss
        if target is not None and anchor is not None:
            values += [
                (target[0] - anchor[0]) / panel_w,
                (target[1] - anchor[1]) / panel_h,
            ]
        else:
            values += [0.0, 0.0]
        values.append(1.0 if question is not None else 0.0)
        values.append(panel_w / max(width, 1))
        values.append(panel_h / max(height, 1))
        return values


def _distance(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def feature_spec_from_config(
    config,
    use_minimap: bool = False,
) -> FeatureSpec:
    """从游戏配置推导特征规格（能力数 = 全角色技能键并集）。

    录制、推理、建库都必须从这里取规格：手写 FeatureSpec 很容易漏字段，
    而漏掉的字段不会报错，只会变成恒零通道。
    """
    from .action_space import union_ability_keys

    roles = getattr(getattr(config, "characters", None), "roles", []) or []
    ability_keys = union_ability_keys(roles)
    move = getattr(getattr(config, "keys", None), "move", None)
    move_keys = (
        move.left,
        move.right,
        move.up,
        move.down,
    ) if move is not None else ("left", "right", "up", "down")
    recovery = getattr(config, "stuck_recovery", None)
    return FeatureSpec(
        ability_count=len(ability_keys),
        use_minimap=use_minimap,
        move_keys=move_keys,
        scene_top_ratio=float(getattr(recovery, "crop_top_ratio", 0.12)),
        scene_bottom_ratio=float(getattr(recovery, "crop_bottom_ratio", 0.22)),
    )


def state_label(value: object) -> str:
    """状态可能是枚举或字符串。"""
    return getattr(value, "value", str(value))


def ui_flag_values(ui: Mapping | frozenset) -> frozenset[str]:
    return frozenset(str(item) for item in ui)
