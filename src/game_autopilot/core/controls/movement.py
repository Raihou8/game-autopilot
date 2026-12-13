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
    def __init__(
        self,
        controller,
        model: Optional[MoveSpeedModel] = None,
        keys: Optional[dict[Direction, str]] = None,
        dash_gap: float = 0.05,
        now: Callable[[], float] = time.monotonic,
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
        self._held: Optional[Direction] = None
        self._deadline: Optional[float] = None

        # 技能演出会吞掉方向键双击，演出结束后只按住会变成"走"。
        # 放完技能后打开一个补双击窗口，窗口内隔一段时间补一次双击，
        # 直到角色真正跑起来（旧项目的 mark_attack 行为）。
        self._redash_until = 0.0
        self._redash_next = 0.0
        self.redash_window = 3.0
        self.redash_interval = 0.5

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
    ) -> None:
        updates = {}
        if reference_distance is not None and reference_distance > 0:
            updates["reference_distance"] = reference_distance
        if max_hold is not None and max_hold > 0:
            updates["max_hold"] = max_hold
        if updates:
            self._model = replace(self._model, **updates)

    def hold_duration(self, distance_px: float) -> float:
        return self._model.hold_duration(distance_px)

    def scale_threshold(self, base_px: float) -> float:
        return self._model.scale_threshold(base_px)

    def hold(self, direction: Direction) -> None:
        if direction not in self._keys:
            return
        if self._held == direction and self._deadline is None:
            self._maybe_redash()
            return
        self._release()
        self._start_run(direction)

    def mark_attack(self) -> None:
        """记录一次技能释放，随后补双击让角色重新跑起来。"""
        now = self._now()
        self._redash_until = now + self.redash_window
        self._redash_next = now + 0.2

    def _start_run(self, direction: Direction) -> None:
        key = self._keys[direction]
        self._controller.key_down(key)
        if self._dash_gap:
            time.sleep(self._dash_gap)
        self._controller.key_up(key)
        if self._dash_gap:
            time.sleep(self._dash_gap)
        self._controller.key_down(key)
        self._held = direction
        self._deadline = None

    def _maybe_redash(self) -> None:
        if self._held is None:
            return
        now = self._now()
        if (
            self._redash_until <= 0.0
            or now > self._redash_until
            or now < self._redash_next
        ):
            return
        self._redash_next = now + self.redash_interval
        direction = self._held
        self._release()
        self._start_run(direction)

    def step(self, direction: Direction, distance_px: float) -> bool:
        if direction not in self._keys:
            return False
        duration = self._model.hold_duration(distance_px)
        if duration <= 0:
            return False
        self._release()
        self._controller.key_down(self._keys[direction])
        self._held = direction
        self._deadline = self._now() + duration
        return True

    def approach(self, direction: Direction, distance_px: float) -> None:
        if self._model.needs_hold(distance_px):
            self.hold(direction)
        else:
            self.step(direction, distance_px)

    def stop(self) -> None:
        self._release()

    def update(self) -> None:
        if self._deadline is not None and self._now() >= self._deadline:
            self._release()

    def is_moving(self) -> bool:
        return self._held is not None

    def get_direction(self) -> Optional[Direction]:
        return self._held

    def _release(self) -> None:
        if self._held is not None:
            self._controller.key_up(self._keys[self._held])
        self._held = None
        self._deadline = None
