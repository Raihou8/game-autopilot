from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Callable, Sequence

from .actions import Action, Attack, Click, Move, Press, Stop, Turn, UseAbility
from .controls.keymap import Ability, KeyMap
from .logging import throttle
from .observation import Entity, Observation, edge_gap, nearest
from .types import Direction


@dataclass
class _AbilityRuntime:
    ability: Ability
    last_used: float = float("-inf")


class AbilityQueue:
    """轮转技能调度器，负责冷却记账与演出锁。

    技能按键必须**非阻塞**：原来用 `key_press`（内部 sleep 0.1s + 人性化延迟），
    放两个技能就阻塞 0.3~0.6s，主循环在这段时间里不截图、不判断、不按方向键。
    实测 30 秒 Boss 战里按键阻塞累计 31.65s（105%），主循环被挤得没有空隙，
    角色表现就是「按了方向却不跑」。

    现在改为「按下 + 定时松开」，并把技能演出时间记进 `busy_until`，
    演出期间策略不会反复下发无效的移动指令。
    """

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
        self._busy_until = 0.0
        self._pending: list[tuple[float, str]] = []

    def _build(self, abilities: Sequence[Ability]) -> list[_AbilityRuntime]:
        return [
            _AbilityRuntime(ability)
            for ability in abilities
            if ability.keys
            and not any(key.lower() in self._excluded for key in ability.keys)
        ]

    def reload(self, abilities: Sequence[Ability]) -> None:
        self.release()
        self._abilities = self._build(abilities)
        self._cursor = 0

    def __len__(self) -> int:
        return len(self._abilities)

    def busy(self) -> bool:
        """角色是否仍在技能演出里（此时方向键无效）。"""
        return bool(self._pending) or self._clock() < self._busy_until

    def remaining(self) -> float:
        return max(0.0, self._busy_until - self._clock())

    def ready_count(self) -> int:
        """当前有多少技能不在冷却中（可以用来决定是否需要继续跑位）。"""
        now = self._clock()
        return sum(
            1
            for runtime in self._abilities
            if now - runtime.last_used >= runtime.ability.cooldown
        )

    def update(self) -> None:
        """推进技能按键的「定时松开」队列。由主循环每帧调用。"""
        now = self._clock()
        still: list[tuple[float, str]] = []
        for release_at, key in self._pending:
            if now >= release_at:
                try:
                    self._controller.key_up(key)
                except Exception:  # noqa: BLE001
                    pass
            else:
                still.append((release_at, key))
        self._pending = still

    def release(self) -> None:
        for _, key in self._pending:
            try:
                self._controller.key_up(key)
            except Exception:  # noqa: BLE001
                pass
        self._pending.clear()
        self._busy_until = 0.0

    def use_next(self, count: int = 1) -> int:
        """放最多 count 个技能，**不阻塞**。

        按键按下后由 `update()` 定时松开；连招内的多个键用 `combo_interval`
        错开，但整体只占用极短的主循环时间。
        """
        cast = 0
        if not self._abilities or count <= 0:
            return 0
        now = self._clock()
        press = 0.05                     # 单键按下的时长（游戏只认下降沿）
        for _ in range(len(self._abilities)):
            if cast >= count:
                break
            runtime = self._abilities[self._cursor]
            self._cursor = (self._cursor + 1) % len(self._abilities)
            if now - runtime.last_used < runtime.ability.cooldown:
                continue
            runtime.last_used = now
            offset = 0.0
            for key in runtime.ability.keys:
                at = now + offset
                self._controller.key_down(key)
                self._pending.append((at + press, key))
                offset += self._combo_interval
            cast += 1
            # 演出时间从「最后一个键按下」开始算
            cast_time = float(runtime.ability.cast_time)
            self._busy_until = max(
                self._busy_until, now + offset + max(cast_time, press)
            )
        return cast

    def reset(self) -> None:
        self.release()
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
        # 初始值必须是 -inf：用 0.0 时 `now - 0.0 < interval` 在启动后
        # 头一秒内恒成立，技能和普攻都放不出来（实测会卡住不动）。
        self._last_attack_at = float("-inf")
        self._last_skill_at = float("-inf")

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

    def busy(self) -> bool:
        """角色是否正在技能演出（此时移动/攻击输入都会被游戏忽略）。"""
        return self.queue is not None and self.queue.busy()

    def ready_count(self) -> int:
        """还有几个技能可以放；0 = 全在冷却，此时该继续跑位而不是干站着。"""
        return 0 if self.queue is None else self.queue.ready_count()

    def attack(self, obs: Observation) -> None:
        # 技能演出期间角色被锁，任何攻击/移动输入都会被吞掉：
        # 直接跳过，避免把冷却白耗在放不出来的技能上。
        if self.queue is not None and self.queue.busy():
            return
        target = nearest(obs.of(_enemy_role()), obs.player_point())
        if target is not None and self.cast_skills_for_target(target, obs):
            return
        now = self._clock()
        if now - self._last_attack_at < float(self.settings.attack_interval):
            return
        self._last_attack_at = now
        self.controller.key_press(self.attack_key)

    def cast_skills_for_target(self, target: Entity, obs: Observation) -> bool:
        if self.queue is None or len(self.queue) == 0:
            return False
        count = (self.settings.ability_labels or {}).get(target.label, 0)
        if count <= 0:
            return False

        # 技能射程按 max(skill_range, attack_range) 判定：
        # 只配 skill_range=40 会让角色「够得着却不肯放技能」，一路挤到贴脸
        # 才出手，中途还来回微调 —— 表现就是在 Boss 面前走来走去才放技能。
        # 普攻能在 attack_range 内打到，技能就没理由要求更近。
        skill_range = max(
            int(self.settings.skill_range), int(self.settings.attack_range)
        )
        if obs.player is None:
            # 角色没检出时拿不到可靠间距，宁可只普攻也不要打空
            return False
        origin = obs.player.center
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
        self._last_attack_at = float("-inf")
        self._last_skill_at = float("-inf")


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
                self._combat.attack(self._ctx.obs)
        elif isinstance(action, Turn):
            self._movement.tap(action.direction, action.hold)
        elif isinstance(action, UseAbility):
            if self._queue is not None:
                self._queue.use_next(action.count)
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
        if self._queue is not None:
            self._queue.update()
        # 检查"按着方向键但角色没跑起来"，必要时重新按键。
        # 用 bind() 传进来的最新观测；没有观测就跳过（不误判）。
        ctx = self._ctx
        point = ctx.obs.player.center if (ctx is not None and ctx.obs.player) else None
        if self._movement.observe(point):
            self._log.debug("方向键按着但角色未移动，已重新按键")

    def move_mouse(self, point: tuple[int, int]) -> None:
        rect = self._window.client_screen_rect()
        self._controller.mouse_move(rect.left + point[0], rect.top + point[1])

    def click(self, point: tuple[int, int], double: bool = False) -> None:
        rect = self._window.client_screen_rect()
        self._controller.click(rect.left + point[0], rect.top + point[1], double=double)

    def release_all(self) -> None:
        self._movement.stop()
        if self._queue is not None:
            self._queue.release()
        self._controller.release_all_inputs()
