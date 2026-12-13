from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Callable, Sequence

from .actions import Action, Attack, Click, Move, Press, Stop, UseAbility
from .controls.keymap import Ability, KeyMap
from .logging import throttle
from .observation import Entity, Observation, edge_gap, nearest
from .types import Direction


@dataclass
class _AbilityRuntime:
    ability: Ability
    last_used: float = float("-inf")


class AbilityQueue:
    """轮转技能调度器，负责冷却记账。"""

    def __init__(
        self,
        abilities: Sequence[Ability],
        controller,
        excluded_keys: Sequence[str] = (),
        combo_interval: float = 0.15,
        clock=time.monotonic,
    ):
        excluded = {key.strip().lower() for key in excluded_keys if key.strip()}
        self._excluded = excluded
        self._controller = controller
        self._combo_interval = combo_interval
        self._clock = clock
        self._cursor = 0
        self._abilities = self._build(abilities)

    def _build(self, abilities: Sequence[Ability]) -> list[_AbilityRuntime]:
        return [
            _AbilityRuntime(ability)
            for ability in abilities
            if ability.keys
            and not any(key.lower() in self._excluded for key in ability.keys)
        ]

    def reload(self, abilities: Sequence[Ability]) -> None:
        self._abilities = self._build(abilities)
        self._cursor = 0

    def __len__(self) -> int:
        return len(self._abilities)

    def use_next(self, count: int = 1) -> int:
        cast = 0
        if not self._abilities or count <= 0:
            return 0
        now = self._clock()
        for _ in range(len(self._abilities)):
            if cast >= count:
                break
            runtime = self._abilities[self._cursor]
            self._cursor = (self._cursor + 1) % len(self._abilities)
            if now - runtime.last_used < runtime.ability.cooldown:
                continue
            runtime.last_used = now
            self._execute(runtime.ability)
            cast += 1
        return cast

    def _execute(self, ability: Ability) -> None:
        for index, key in enumerate(ability.keys):
            if index:
                time.sleep(self._combo_interval)
            self._controller.key_press(key)

    def reset(self) -> None:
        for runtime in self._abilities:
            runtime.last_used = float("-inf")
        self._cursor = 0


class CombatHandler:
    """技能与普攻的选择策略；走位决策仍由游戏策略负责。"""

    def __init__(
        self,
        settings,
        controller,
        queue: AbilityQueue | None,
        attack_key: str,
        logger: logging.Logger | None = None,
        clock=time.monotonic,
        label_text: Callable[[str], str] | None = None,
    ):
        self.settings = settings
        self.controller = controller
        self.queue = queue
        self.attack_key = attack_key
        self.logger = logger or logging.getLogger(__name__)
        self._clock = clock
        self._label_text = label_text
        self._last_attack_at = 0.0
        self._last_skill_at = 0.0

    def get_attack_range(self) -> int:
        return int(self.settings.attack_range)

    def set_attack_key(self, key: str) -> None:
        self.attack_key = key

    def get_vertical_range(self) -> int:
        return int(self.settings.attack_vertical_range)

    def get_engagement_range(self, label: str | None, attack_range: int) -> int:
        count = (self.settings.ability_labels or {}).get(label or "", 0)
        if count <= 0:
            return attack_range
        return max(1, min(attack_range, int(self.settings.skill_range)))

    def attack(self, obs: Observation) -> bool:
        target = nearest(obs.of(_enemy_role()), obs.player_point())
        if target is not None and self.cast_skills_for_target(target, obs):
            return True
        now = self._clock()
        if now - self._last_attack_at < float(self.settings.attack_interval):
            return False
        self._last_attack_at = now
        self.controller.key_press(self.attack_key)
        return False

    def cast_skills_for_target(self, target: Entity, obs: Observation) -> bool:
        if self.queue is None or len(self.queue) == 0:
            return False
        count = (self.settings.ability_labels or {}).get(target.label, 0)
        if count <= 0:
            return False

        skill_range = int(self.settings.skill_range)
        if skill_range > 0:
            origin = obs.player_point()
            gap_x, gap_y = edge_gap(origin, target)
            if abs(gap_x) > skill_range or abs(gap_y) > self.get_vertical_range():
                return False

        now = self._clock()
        if now - self._last_skill_at < float(self.settings.trigger_interval):
            return False
        self._last_skill_at = now
        cast = self.queue.use_next(int(count))
        if cast and self.logger is not None:
            display = (
                self._label_text(target.label) if self._label_text else target.label
            )
            if throttle(f"combat.cast.{target.label}", 5.0):
                self.logger.info("目标「%s」，释放 %d 个技能", display, cast)
        return cast > 0

    def reset(self) -> None:
        self._last_attack_at = 0.0
        self._last_skill_at = 0.0


def _enemy_role():
    from .observation import EntityRole

    return EntityRole.ENEMY


class ActionExecutor:
    """把语义动作翻译成输入调用，并在前台检查后执行。"""

    def __init__(
        self,
        controller,
        movement,
        combat: CombatHandler | None,
        ability_queue: AbilityQueue | None,
        keymap: KeyMap,
        window,
        logger: logging.Logger,
    ):
        self._controller = controller
        self._movement = movement
        self._combat = combat
        self._queue = ability_queue
        self._keymap = keymap
        self._window = window
        self._log = logger
        self._ctx = None
        self._blocked_notice_at = 0.0

    def bind(self, ctx) -> None:
        self._ctx = ctx

    def set_keymap(self, keymap: KeyMap) -> None:
        self._keymap = keymap

    def is_foreground(self) -> bool:
        return self._window.is_foreground()

    def execute(self, actions: Sequence[Action]) -> None:
        if not actions:
            return
        if not self.is_foreground():
            self.release_all()
            now = time.monotonic()
            if now - self._blocked_notice_at > 5.0:
                self._blocked_notice_at = now
                self._log.warning(
                    "游戏窗口不在前台（%s），已拦截输入",
                    self._window.foreground_title(),
                )
            return
        for action in actions:
            self._dispatch(action)

    def _dispatch(self, action: Action) -> None:
        if isinstance(action, Stop):
            self._movement.stop()
        elif isinstance(action, Move):
            if action.distance is None:
                self._movement.hold(action.direction)
            else:
                self._movement.approach(action.direction, action.distance)
        elif isinstance(action, Attack):
            if self._combat is not None and self._ctx is not None:
                if self._combat.attack(self._ctx.obs):
                    # 技能演出会吞掉双击；让移动层在之后补双击，避免只走不跑。
                    mark = getattr(self._movement, "mark_attack", None)
                    if callable(mark):
                        mark()
        elif isinstance(action, UseAbility):
            if self._queue is not None and self._queue.use_next(action.count):
                mark = getattr(self._movement, "mark_attack", None)
                if callable(mark):
                    mark()
        elif isinstance(action, Press):
            self.press(action.key)
        elif isinstance(action, Click):
            self.click(action.point, action.double)

    def press(self, key: str) -> bool:
        try:
            actual = self._keymap.resolve(key)
        except KeyError:
            self._log.error("未知语义按键：%s", key)
            return False
        self._controller.key_press(actual)
        return True

    def hold(self, direction: Direction) -> None:
        self._movement.hold(direction)

    def approach(self, direction: Direction, pixels: float) -> None:
        self._movement.approach(direction, pixels)

    def stop(self) -> None:
        self._movement.stop()

    def update(self) -> None:
        self._movement.update()

    def move_mouse(self, point: tuple[int, int]) -> None:
        rect = self._window.client_screen_rect()
        self._controller.mouse_move(rect.left + point[0], rect.top + point[1])

    def click(self, point: tuple[int, int], double: bool = False) -> None:
        rect = self._window.client_screen_rect()
        self._controller.click(rect.left + point[0], rect.top + point[1], double=double)

    def release_all(self) -> None:
        self._movement.stop()
        self._controller.release_all_inputs()
