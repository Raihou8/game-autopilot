from __future__ import annotations

import time
from typing import Callable, Optional

from ....core.actions import Action, Attack, Move, Stop
from ....core.logging import throttle
from ....core.observation import Entity, EntityRole, Observation, edge_gap, nearest
from ....core.session import StepContext
from ....core.types import Direction
from ..config import DnfConfig
from ..states import GameState


class AbyssPolicy:
    """深渊策略：优先打能打到的目标，否则持续向右推进。"""

    def __init__(
        self,
        config: DnfConfig,
        combat,
        session,
        log,
        direction_provider: Optional[Callable] = None,
    ):
        self.config = config
        self.combat = combat
        self.session = session
        self.log = log
        self._direction_provider = direction_provider

        self._last_enemy_center: Optional[tuple[int, int]] = None
        self._last_enemy_seen_at = 0.0
        self._last_target_label: Optional[str] = None
        self._target_memory = 0.35

        self._locked_dir: Optional[Direction] = None
        self._locked_at = 0.0

        self._next_blind_attack = 0.0
        self._room_clear_announced = False
        self._advance_logged_dir: Optional[Direction] = None
        self._edge_notice_at = 0.0

    # ---------- 生命周期 ----------

    def on_run_start(self) -> None:
        self.reset()
        if self.config.dungeon.auto_enter:
            self.session.entry_required = True
            self.log.info("启动后自动进入副本")

    def on_run_end(self, reason: str) -> None:
        self.reset()

    def on_enter_state(self, state: str, ctx: StepContext) -> None:
        if state == GameState.MENU.value:
            # 进入结算提示时先松开方向键，避免下一局游戏重置输入后
            # MovementController 仍以为方向键按着、不再重新按键。
            ctx.io.stop()
            self._room_clear_announced = False
            self._clear_target_memory()
        elif state == GameState.COMBAT.value:
            self._room_clear_announced = False
        elif state == GameState.LOADING.value:
            ctx.timers.wait("loading", self.config.dungeon.loading.timeout)

    def on_exit_state(self, state: str, ctx: StepContext) -> None:
        pass

    def reset(self) -> None:
        self._clear_target_memory()
        self._room_clear_announced = False
        self._locked_dir = None
        self._locked_at = 0.0
        self._next_blind_attack = 0.0
        self._advance_logged_dir = None

    # ---------- 主流程 ----------

    def tick(self, ctx: StepContext) -> list[Action]:
        state = ctx.state
        if state in (
            GameState.STUCK_RECOVERY.value,
            GameState.MENU.value,
            GameState.CARD_FLIP.value,
            GameState.DEAD.value,
        ):
            return []

        if self.session.switch_requested or self.session.entry_required:
            return []

        if self.session.fatigue_exhausted and not self.session.can_switch:
            self.log.info("疲劳已耗尽，停止")
            ctx.request_stop("疲劳耗尽")
            return []

        if self.session.should_rotate() and not self.session.can_switch:
            self.log.info(
                "已达到 %d 次刷图上限，没有可轮换角色，停止",
                self.session.run_limit,
            )
            ctx.request_stop("已刷满次数")
            return []

        if state == GameState.LOADING.value and not ctx.timers.ready("loading"):
            return []

        if state == GameState.COMBAT.value:
            self._room_clear_announced = False
            return self._combat_actions(ctx.obs)

        if state == GameState.TRANSITIONING.value:
            return self._transition_actions(ctx.obs)

        if ctx.obs.has(EntityRole.ENEMY):
            return [Stop()]

        return self._advance_actions(ctx.obs, ctx.frame.image)

    # ---------- 战斗 ----------

    def _combat_actions(self, obs: Observation) -> list[Action]:
        target = nearest(obs.of(EntityRole.ENEMY), obs.player_point())
        if target is None:
            return self._pursue_actions(obs)

        if obs.player is None:
            return self._blind_actions(obs, target)

        self._remember(target)
        attack_range = self.combat.get_attack_range()
        engagement = self.combat.get_engagement_range(target.label, attack_range)
        if self._in_range(obs, target, engagement):
            return [Stop(), Attack()]
        return self._approach_actions(
            obs,
            target,
            int(self.config.combat.approach_threshold),
            clamp_edges=True,
        )

    def _blind_actions(self, obs: Observation, target: Entity) -> list[Action]:
        dx = target.center[0] - obs.screen[0] // 2
        now = time.monotonic()
        if abs(dx) <= 40 or now >= self._next_blind_attack:
            if now >= self._next_blind_attack:
                self._next_blind_attack = now + 0.7
                self._remember(target)
                return [Stop(), Attack()]
            return [Stop()]

        direction: Optional[Direction] = Direction.RIGHT if dx > 0 else Direction.LEFT
        direction = self._locked_direction(direction, dx)
        direction = self._clamp_direction(obs, direction)
        if direction is None:
            return [Stop()]
        return [Move(direction)]

    def _pursue_actions(self, obs: Observation) -> list[Action]:
        if self._last_enemy_center is None:
            return [Stop()]
        if time.monotonic() - self._last_enemy_seen_at > self._target_memory:
            self._clear_target_memory()
            return [Stop()]

        origin = obs.player_point()
        target_x, target_y = self._last_enemy_center
        dx = target_x - origin[0]
        dy = target_y - origin[1]

        attack_range = self.combat.get_attack_range()
        engagement = self.combat.get_engagement_range(self._last_target_label, attack_range)
        vertical = self.combat.get_vertical_range()
        if abs(dx) <= engagement and abs(dy) <= vertical:
            return [Stop(), Attack()]

        threshold = int(self.config.combat.approach_threshold)
        if abs(dx) > threshold or abs(dx) >= abs(dy):
            direction = Direction.LEFT if dx < 0 else Direction.RIGHT
            distance = abs(dx)
        else:
            direction = Direction.UP if dy < 0 else Direction.DOWN
            distance = abs(dy)

        if not self.config.combat.allow_vertical_move:
            if abs(dx) <= threshold:
                return [Stop()]
            direction = Direction.LEFT if dx < 0 else Direction.RIGHT
            distance = abs(dx)

        if direction.is_horizontal:
            direction = self._locked_direction(direction, dx)
        direction = self._clamp_direction(obs, direction)
        if direction is None:
            return [Stop()]
        return [Move(direction, distance)]

    # ---------- 推进与门 ----------

    def _transition_actions(self, obs: Observation) -> list[Action]:
        door = nearest(obs.of(EntityRole.EXIT), obs.player_point())
        if door is None:
            return [Stop()]
        return self._approach_actions(
            obs, door, int(self.config.combat.approach_threshold)
        )

    def _advance_actions(self, obs: Observation, image=None) -> list[Action]:
        if not self._room_clear_announced:
            self._room_clear_announced = True
            if throttle("abyss.room_clear", 10.0):
                self.log.info("房间已清空，继续推进")

        if obs.has(EntityRole.EXIT):
            return self._transition_actions(obs)

        direction: Optional[Direction] = Direction.RIGHT
        if self._direction_provider is not None:
            try:
                raw = self._direction_provider(obs, image)
                if raw:
                    direction = Direction(raw)
            except Exception as error:
                self.log.warning("推进方向规划失败，回退向右：%s", error)

        direction = self._locked_direction(direction, 0.0, min_hold=1.0, switch_margin=0.0)
        if direction is None:
            return [Stop()]
        if direction != self._advance_logged_dir:
            self._advance_logged_dir = direction
            self.log.info("没有敌人或门，向%s移动", direction.label)
        return [Move(direction)]

    # ---------- 移动辅助 ----------

    def _approach_actions(
        self,
        obs: Observation,
        target: Entity,
        threshold: int,
        clamp_edges: bool = False,
    ) -> list[Action]:
        if not self.config.combat.allow_vertical_move:
            return self._horizontal_approach(obs, target, clamp_edges)

        gap_x, gap_y = edge_gap(obs.player_point(), target)
        if abs(gap_x) >= abs(gap_y):
            direction = Direction.LEFT if gap_x < 0 else Direction.RIGHT
            gap = abs(gap_x)
        else:
            direction = Direction.UP if gap_y < 0 else Direction.DOWN
            gap = abs(gap_y)

        if gap < 1:
            return [Stop()]
        if direction.is_horizontal:
            direction = self._locked_direction(direction, gap_x)
        if clamp_edges:
            direction = self._clamp_direction(obs, direction)
            if direction is None:
                return [Stop()]
        return [Move(direction, gap)]

    def _horizontal_approach(
        self, obs: Observation, target: Entity, clamp_edges: bool
    ) -> list[Action]:
        gap_x, _ = edge_gap(obs.player_point(), target)
        if abs(gap_x) < 1:
            return [Stop()]
        direction: Optional[Direction] = Direction.LEFT if gap_x < 0 else Direction.RIGHT
        direction = self._locked_direction(direction, gap_x)
        if clamp_edges:
            direction = self._clamp_direction(obs, direction)
            if direction is None:
                return [Stop()]
        return [Move(direction, abs(gap_x))]

    def _in_range(self, obs: Observation, target: Entity, range_x: float) -> bool:
        gap_x, gap_y = edge_gap(obs.player_point(), target)
        return abs(gap_x) <= range_x and abs(gap_y) <= self.combat.get_vertical_range()

    def _locked_direction(
        self,
        direction: Optional[Direction],
        gap_px: float = 0.0,
        min_hold: float = 0.6,
        switch_margin: float = 60.0,
    ) -> Optional[Direction]:
        if direction not in (Direction.LEFT, Direction.RIGHT):
            return direction
        now = time.monotonic()
        current = self._locked_dir
        if direction == current:
            return direction
        if (
            current is not None
            and now - self._locked_at < min_hold
            and abs(gap_px) < switch_margin
        ):
            return current
        self._locked_dir = direction
        self._locked_at = now
        return direction

    def _clamp_direction(
        self, obs: Observation, direction: Optional[Direction]
    ) -> Optional[Direction]:
        if direction not in (Direction.LEFT, Direction.RIGHT):
            return direction
        if obs.player is None:
            return direction
        margin = int(self.config.combat.screen_edge_margin)
        if margin <= 0:
            return direction
        width = obs.screen[0]
        player_x = obs.player.center[0]
        if direction == Direction.RIGHT and player_x >= width - margin:
            self._notice_edge(player_x, "右")
            return None
        if direction == Direction.LEFT and player_x <= margin:
            self._notice_edge(player_x, "左")
            return None
        return direction

    def _notice_edge(self, player_x: int, side: str) -> None:
        now = time.monotonic()
        if now - self._edge_notice_at < 10.0:
            return
        self._edge_notice_at = now
        self.log.info(
            "角色已贴近屏幕%s边缘（x=%d），不再朝该方向移动",
            side,
            player_x,
        )

    def _remember(self, target: Entity) -> None:
        self._last_enemy_center = target.center
        self._last_enemy_seen_at = time.monotonic()
        self._last_target_label = target.label

    def _clear_target_memory(self) -> None:
        self._last_enemy_center = None
        self._last_target_label = None

    def status(self) -> dict:
        return {
            "room_clear_announced": self._room_clear_announced,
            "last_enemy_center": self._last_enemy_center,
            "last_target_label": self._last_target_label,
            "locked_dir": self._locked_dir.value if self._locked_dir else None,
        }
