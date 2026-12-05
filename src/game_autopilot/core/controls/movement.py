from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Callable, Optional

from ..types import Direction

MIN_HOLD = 0.02


@dataclass
class MoveSpeedModel:
    press_sleep: float = 0.55
    run_sleep: float = 0.075
    move_speed: float = 1.0
    reference_distance: float = 150.0
    max_hold: float = 1.2

    def raw_hold(self, distance_px: float) -> float:
        if distance_px <= 0:
            return 0.0
        return self.press_sleep * (distance_px / self.reference_distance)

    def hold_duration(self, distance_px: float) -> float:
        if distance_px <= 0:
            return 0.0
        base = min(max(self.raw_hold(distance_px), self.run_sleep), self.max_hold)
        return base / max(self.move_speed, MIN_HOLD)

    def needs_hold(self, distance_px: float) -> bool:
        return self.raw_hold(distance_px) >= self.max_hold

    def scale_threshold(self, base_px: float) -> float:
        return base_px * self.move_speed


class MovementController:
    """方向键按住/松开管理。

    支持**多方向同时按住**（斜向）。原来 `_held` 是单个 Direction，
    每次按新方向都会先 `_release()` 上一个，所以右+上永远发不出去：
    按下"上"的瞬间"右"就被松开了。DNF 是 8 向移动，斜向必须能同时按住。

    同一轴上的互斥（左/右、上/下）仍由调用方保证；这里只在收到相反方向
    时自动松开同轴的另一个键，避免左+右同时按住导致角色原地不动。
    """

    # 同轴互斥对：按住其中一个时，另一个必须松开
    OPPOSITES = {
        Direction.LEFT: Direction.RIGHT,
        Direction.RIGHT: Direction.LEFT,
        Direction.UP: Direction.DOWN,
        Direction.DOWN: Direction.UP,
    }

    def __init__(
        self,
        controller,
        model: Optional[MoveSpeedModel] = None,
        keys: Optional[dict[Direction, str]] = None,
        dash_gap: float = 0.05,
        now: Callable[[], float] = time.monotonic,
        stall_pixels: float = 4.0,
        stall_frames: int = 4,
        kick_cooldown: float = 0.35,
    ):
        self._controller = controller
        self._model = model or MoveSpeedModel()
        self._keys = keys or {
            Direction.LEFT: "left",
            Direction.RIGHT: "right",
            Direction.UP: "up",
            Direction.DOWN: "down",
        }
        self._dash_gap = dash_gap
        self._now = now
        self._held: set[Direction] = set()
        self._deadlines: dict[Direction, float] = {}

        # 「按着键却没跑起来」的自愈参数。
        # DNF 里从静止（技能后摇、被击退、贴墙）按住方向键，角色经常不立刻起步，
        # 必须重新按一下才动。这里靠逐帧比对角色位置来发现这种情况。
        self._stall_pixels = max(0.0, float(stall_pixels))
        self._stall_frames_needed = max(1, int(stall_frames))
        self._kick_cooldown = max(0.0, float(kick_cooldown))
        self._last_point: Optional[tuple[int, int]] = None
        self._stall_frames = 0
        self._last_kick_at = float("-inf")
        self._kick_count = 0

    @property
    def model(self) -> MoveSpeedModel:
        return self._model

    def set_speed(
        self,
        move_speed: float,
        press_sleep: Optional[float] = None,
        run_sleep: Optional[float] = None,
    ) -> None:
        safe_speed = move_speed if move_speed and move_speed > 0 else 1.0
        updates = {"move_speed": safe_speed}
        if press_sleep is not None and press_sleep > 0:
            updates["press_sleep"] = press_sleep
        if run_sleep is not None and run_sleep > 0:
            updates["run_sleep"] = run_sleep
        self._model = replace(self._model, **updates)

    def set_keys(self, keys: dict[Direction, str]) -> None:
        self._keys = dict(keys)
        self._release()

    def configure(
        self,
        reference_distance: Optional[float] = None,
        max_hold: Optional[float] = None,
        stall_pixels: Optional[float] = None,
        stall_frames: Optional[int] = None,
        kick_cooldown: Optional[float] = None,
    ) -> None:
        updates = {}
        if reference_distance is not None and reference_distance > 0:
            updates["reference_distance"] = reference_distance
        if max_hold is not None and max_hold > 0:
            updates["max_hold"] = max_hold
        if updates:
            self._model = replace(self._model, **updates)
        if stall_pixels is not None and stall_pixels >= 0:
            self._stall_pixels = float(stall_pixels)
        if stall_frames is not None and stall_frames >= 1:
            self._stall_frames_needed = int(stall_frames)
        if kick_cooldown is not None and kick_cooldown >= 0:
            self._kick_cooldown = float(kick_cooldown)

    def hold_duration(self, distance_px: float) -> float:
        return self._model.hold_duration(distance_px)

    def scale_threshold(self, base_px: float) -> float:
        return self._model.scale_threshold(base_px)

    def hold(self, direction: Direction) -> None:
        """持续按住该方向，**不影响其他方向**（斜向靠这个实现）。

        首次按下时插入原来的双击（key_up/key_down 之间留 gap）：
        部分游戏对"从静止直接长按"响应不佳，需要一次脉冲起步。
        已经按住的方向重复调用是空操作。
        """
        if direction not in self._keys:
            return
        if direction in self._held and direction not in self._deadlines:
            return

        self._release_opposite(direction)
        key = self._keys[direction]
        if direction not in self._held:
            self._controller.key_down(key)
            if self._dash_gap:
                time.sleep(self._dash_gap)
                self._controller.key_up(key)
                time.sleep(self._dash_gap)
                self._controller.key_down(key)
            self._held.add(direction)
        self._deadlines.pop(direction, None)

    def step(self, direction: Direction, distance_px: float) -> bool:
        """按住该方向一段时长后自动松开；不打断其他方向。"""
        if direction not in self._keys:
            return False
        duration = self._model.hold_duration(distance_px)
        if duration <= 0:
            return False

        self._release_opposite(direction)
        if direction not in self._held:
            self._controller.key_down(self._keys[direction])
            self._held.add(direction)
        self._deadlines[direction] = self._now() + duration
        return True

    def approach(self, direction: Direction, distance_px: float) -> None:
        if self._model.needs_hold(distance_px):
            self.hold(direction)
        else:
            self.step(direction, distance_px)

    def tap(self, direction: Direction, hold: float = 0.06) -> bool:
        """轻点一下方向键：只改变朝向，几乎不产生位移。

        转身不能复用 `step()`：`hold_duration` 有 `run_sleep` 下限（75ms），
        按下去角色会真的迈出一步，连续转身会把角色带离目标。
        """
        if direction not in self._keys:
            return False
        self._release()
        key = self._keys[direction]
        self._controller.key_down(key)
        try:
            time.sleep(max(float(hold), 0.0))
        finally:
            self._controller.key_up(key)
        return True

    def stop(self) -> None:
        self._release()

    def update(self) -> None:
        """松开到时的一次性方向键。"""
        if not self._deadlines:
            return
        now = self._now()
        expired = [
            direction
            for direction, deadline in self._deadlines.items()
            if now >= deadline
        ]
        for direction in expired:
            self._deadlines.pop(direction, None)
            self._release_one(direction)

    def observe(self, player_point: Optional[tuple[int, int]]) -> bool:
        """喂入当前帧的角色位置，检测「按着方向键却没跑起来」并自愈。

        返回 True 表示这一帧重新按了一次键（called "kick"）。

        为什么需要这个：DNF 在技能后摇/被击退/贴墙时，按住方向键角色不会
        立刻起步，必须重新按一下。原来只管发键、不检查角色是否真的动了，
        表现就是「按了方向键但角色没跑起来、只能慢慢挪」。
        """
        if player_point is None:
            # 角色没检出：不能据此判断"没动"，清掉计数避免误判
            self._last_point = None
            self._stall_frames = 0
            return False

        x, y = int(player_point[0]), int(player_point[1])
        previous = self._last_point
        self._last_point = (x, y)

        # 没按方向键，或正在走一次性的 step（本来就快到点松开）：
        # 不算"该跑却没跑"，直接重置。
        if not self._held:
            self._stall_frames = 0
            return False

        if previous is None:
            return False

        moved = abs(x - previous[0]) + abs(y - previous[1])
        if moved >= self._stall_pixels:
            self._stall_frames = 0
            return False

        self._stall_frames += 1
        if self._stall_frames < self._stall_frames_needed:
            return False

        now = self._now()
        if now - self._last_kick_at < self._kick_cooldown:
            return False

        self._last_kick_at = now
        self._stall_frames = 0
        self._kick()

    def _kick(self) -> None:
        """重新按一次当前按住的方向：松开立即再按下，不改朝向也不松太久。"""
        directions = tuple(self._held)
        for direction in directions:
            key = self._keys.get(direction)
            if not key:
                continue
            try:
                self._controller.key_up(key)
                time.sleep(self._dash_gap or 0.02)
                self._controller.key_down(key)
            except Exception:  # noqa: BLE001
                pass
        self._kick_count += 1

    def kick_count(self) -> int:
        """累计重新按键次数（供日志/诊断）。"""
        return self._kick_count

    def is_moving(self) -> bool:
        return bool(self._held)

    def get_direction(self) -> Optional[Direction]:
        """当前主方向（供卡住恢复使用）。

        多方向时优先返回水平方向：白图推进以横向为主，
        卡住恢复按水平方向反向脱离更安全。
        """
        for direction in (Direction.LEFT, Direction.RIGHT):
            if direction in self._held:
                return direction
        for direction in (Direction.UP, Direction.DOWN):
            if direction in self._held:
                return direction
        return None

    def held_directions(self) -> frozenset[Direction]:
        """当前按住的所有方向（新增，用于斜向诊断）。"""
        return frozenset(self._held)

    def _release_opposite(self, direction: Direction) -> None:
        """松开同轴的反方向，避免左+右同时按住。"""
        opposite = self.OPPOSITES.get(direction)
        if opposite in self._held:
            self._release_one(opposite)

    def _release_one(self, direction: Direction) -> None:
        if direction in self._held:
            key = self._keys.get(direction)
            if key:
                self._controller.key_up(key)
            self._held.discard(direction)
        self._deadlines.pop(direction, None)

    def _release(self) -> None:
        for direction in tuple(self._held):
            key = self._keys.get(direction)
            if key:
                self._controller.key_up(key)
        self._held.clear()
        self._deadlines.clear()
