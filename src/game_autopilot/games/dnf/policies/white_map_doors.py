"""白图-门导航策略（生命巡礼/风暴逆鳞）。

白图有两种导航方式，由 `white_map.navigation` 选择：
- rooms：房间推进 + 路径规划（普通白图）；
- doors：本策略，按小地图方向找地面传送圆环/光柱进门。

与深渊的区别：房间清空后不再一路向右，而是：
1. 解析右上角小地图，得到下一间相对当前房间的方向；
2. 检测地面传送圆环/光柱；
3. 按小地图方向选门，走到圆环上（踩上去自动进下一间）；
4. 小地图玩家格变化 = 真的换房间了。

战斗部分直接复用 AbyssPolicy（目标选择/追击/技能/普攻）。
"""

from __future__ import annotations

from typing import Optional

from ....core.actions import Action, Move, Stop
from ....core.observation import EntityRole
from ....core.session import StepContext
from ....core.types import Direction
from ..config import DnfConfig
from ..nav.doors import Door, DoorPortalDetector, choose_door
from ..nav.minimap import MinimapParser, MinimapState
from ..states import GameState
from .abyss import AbyssPolicy


class WhiteMapDoorPolicy(AbyssPolicy):
    def __init__(self, config: DnfConfig, combat, session, log):
        super().__init__(config, combat, session, log)
        settings = config.white_map
        self.minimap = MinimapParser(region=settings.minimap.region)
        self.door_detector = DoorPortalDetector(
            stable_frames=settings.door.stable_frames,
            window_frames=settings.door.window_frames,
            stability_radius=settings.door.stability_radius,
        )
        self._minimap_interval = settings.minimap.interval
        self._minimap_timeout = settings.minimap.timeout
        self._room_change_radius = settings.minimap.room_change_radius
        self._door_wait = settings.door.wait_seconds
        self._track_radius = settings.door.track_radius
        self._enter_radius = settings.enter.radius
        self._enter_vertical_tolerance = settings.enter.vertical_tolerance
        self._enter_timeout = settings.enter.timeout
        self._foot_offset = settings.enter.foot_offset
        self._search_step = 60.0

        self._minimap_state = MinimapState()
        self._last_minimap_at = 0.0
        self._minimap_lost_at: Optional[float] = None
        self._last_player_cell: Optional[tuple] = None
        self._room_started_at = 0.0
        self._doors = []
        self._chosen_door: Optional[Door] = None
        self._failed_doors = []
        self._entering = False
        self._enter_started_at = 0.0
        self._last_travel_direction: Optional[str] = None
        self._previous_direction: Optional[str] = None

    # ---------- 生命周期 ----------

    def on_run_start(self) -> None:
        super().on_run_start()
        self._reset_all()

    def reset(self) -> None:
        super().reset()
        self._reset_all()

    def _reset_all(self) -> None:
        self._reset_room_state()
        self._last_player_cell = None
        self._previous_direction = None
        self._minimap_state = MinimapState()
        self._last_minimap_at = 0.0
        self._minimap_lost_at = None
        self._room_started_at = 0.0
        self._last_travel_direction = None

    def on_enter_state(self, state: str, ctx: StepContext) -> None:
        super().on_enter_state(state, ctx)
        if state == GameState.MENU.value:
            self._room_clear_announced = False
            self._reset_room_state()
        elif state == GameState.COMBAT.value:
            self._room_clear_announced = False
        elif state == GameState.LOADING.value:
            self._on_enter_loading()

    def _on_enter_loading(self) -> None:
        self._reset_room_state()
        if self._last_travel_direction:
            self._previous_direction = self._opposite(self._last_travel_direction)
        self._last_travel_direction = None
        self._last_player_cell = None
        self._room_clear_announced = False
        self._room_started_at = 0.0
        self._last_minimap_at = 0.0

    def _reset_room_state(self) -> None:
        self.door_detector.reset()
        self._doors = []
        self._chosen_door = None
        self._failed_doors = []
        self._entering = False
        self._enter_started_at = 0.0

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
            ctx.request_stop("疲劳耗尽")
            return []
        if self.session.should_rotate() and not self.session.can_switch:
            ctx.request_stop("已刷满次数")
            return []
        if state == GameState.LOADING.value and not ctx.timers.ready("loading"):
            return []

        if state == GameState.COMBAT.value:
            self._room_clear_announced = False
            return self._combat_actions(ctx.obs)

        if ctx.obs.has(EntityRole.ENEMY):
            return [Stop()]

        return self._advance_ctx(ctx)

    def _advance_ctx(self, ctx: StepContext) -> list[Action]:
        obs = ctx.obs
        image = ctx.frame.image
        now = ctx.frame.captured_at

        if not self._room_clear_announced:
            self._log("当前房间已清空，开始找门")
            self._room_clear_announced = True
            self._room_started_at = now
            self._reset_room_state()
            self._last_travel_direction = None

        self._refresh_minimap(ctx, now)
        if (
            self._minimap_lost_at is not None
            and now - self._minimap_lost_at > self._minimap_timeout
        ):
            self._log("小地图持续不可用，退回向右推进")
            return super()._advance_actions(obs, image)

        doors = self.door_detector.detect(image, stable=True)
        all_doors = self.door_detector.last_candidates
        if doors:
            self._doors = doors

        if self._chosen_door is not None:
            matched = self._nearest_door(all_doors, self._chosen_door)
            if matched is not None:
                self._chosen_door = matched

        expected = self._next_direction()

        if self._chosen_door is None:
            candidates = [door for door in doors if not self._is_failed(door)]
            self._chosen_door = choose_door(
                candidates or doors, expected, obs.player_point()
            )
            if self._chosen_door is not None:
                self._log(
                    f"选门：{self._chosen_door.kind}@"
                    f"({self._chosen_door.x},{self._chosen_door.y}) "
                    f"期望方向={expected}"
                )

        door = self._chosen_door
        if door is None:
            if now - self._room_started_at < self._door_wait:
                return [Stop()]
            direction = expected or "right"
            self._last_travel_direction = direction
            self._log(f"没有稳定门，按小地图方向 {direction} 搜索")
            if direction in ("left", "right"):
                return [Move(self._direction(direction))]
            return [Move(self._direction(direction), self._search_step)]

        if self._entering:
            if now - self._enter_started_at < self._enter_timeout:
                return [Stop()]
            self._log("踩圆环后超时未换房间，放弃这扇门重找")
            self._failed_doors.append((door.x, door.y))
            self._chosen_door = None
            self._entering = False
            return [Stop()]

        player = obs.player_point()
        if self._at_door(player, door):
            self._entering = True
            self._enter_started_at = now
            self._log(f"到达门前，等待进下一间：{door.kind}@({door.x},{door.y})")
            return [Stop()]

        return self._move_to_door_actions(player, door)

    # ---------- 小地图 ----------

    def _refresh_minimap(self, ctx: StepContext, now: float) -> None:
        if now - self._last_minimap_at < self._minimap_interval:
            return
        self._last_minimap_at = now
        state = self.minimap.parse(
            ctx.frame.image, previous_direction=self._previous_direction
        )
        if not state.valid:
            if self._minimap_lost_at is None:
                self._minimap_lost_at = now
            return
        self._minimap_lost_at = None

        cell = state.player_cell or state.player
        if self._last_player_cell is None:
            self._last_player_cell = cell
            self._room_started_at = now
        elif cell is not None:
            # 踩环后必须等小地图玩家格变化才算真的进下一间；
            # 平时走动时最近峰值也可能小幅变化，用更大的阈值避免误重置。
            threshold = (
                self._room_change_radius
                if self._entering
                else max(self._room_change_radius, 12.0)
            )
            if self._distance(cell, self._last_player_cell) > threshold:
                self._log(f"小地图房间变化 {self._last_player_cell} -> {cell}")
                was_entering = self._entering
                self._last_player_cell = cell
                self._room_started_at = now
                self._reset_room_state()
                if was_entering:
                    self._log("已进入下一间")
                if self._last_travel_direction:
                    self._previous_direction = self._opposite(
                        self._last_travel_direction
                    )
                self._last_travel_direction = None
            else:
                self._last_player_cell = cell

        # 方向短暂丢失（BOSS 图标被特效盖住/玩家箭头不清）时保留上一次有效方向。
        if (
            state.next_direction is not None
            or self._minimap_state.next_direction is None
        ):
            self._minimap_state = state

    def _next_direction(self) -> Optional[str]:
        state = self._minimap_state
        if state.next_direction:
            return state.next_direction
        if state.player is not None and state.boss is not None:
            return MinimapParser._boss_direction(state.player, state.boss)
        if self._previous_direction:
            return self._previous_direction
        return None

    # ---------- 门 ----------

    def _at_door(self, player, door: Door) -> bool:
        dx = abs(player[0] - door.x)
        target_y = door.y - self._foot_offset
        dy = abs(player[1] - target_y)
        return (
            dx <= self._enter_radius
            and dy <= self._enter_vertical_tolerance
        )

    def _move_to_door_actions(self, player, door: Door) -> list[Action]:
        # 先对齐 x，再对齐圆环地面 y（角色中心比脚底高 foot_offset）。
        dx = door.x - player[0]
        if abs(dx) > self._enter_radius:
            direction = "left" if dx < 0 else "right"
            self._last_travel_direction = direction
            return [Move(self._direction(direction), abs(dx))]

        target_y = door.y - self._foot_offset
        dy = target_y - player[1]
        if abs(dy) > self._enter_radius:
            direction = "down" if dy > 0 else "up"
            self._last_travel_direction = direction
            return [Move(self._direction(direction), abs(dy))]

        return [Stop()]

    def _nearest_door(self, candidates, chosen: Door) -> Optional[Door]:
        best = None
        best_distance = self._track_radius
        for door in candidates:
            distance = self._distance((door.x, door.y), (chosen.x, chosen.y))
            if distance <= best_distance:
                best = door
                best_distance = distance
        return best

    def _is_failed(self, door: Door) -> bool:
        return any(
            self._distance((door.x, door.y), failed) < 30.0
            for failed in self._failed_doors
        )

    # ---------- 辅助 ----------

    @staticmethod
    def _direction(value: str) -> Direction:
        try:
            return Direction(value)
        except ValueError:
            return Direction.RIGHT

    @staticmethod
    def _opposite(direction: Optional[str]) -> Optional[str]:
        return {
            "left": "right",
            "right": "left",
            "up": "down",
            "down": "up",
        }.get(direction)

    @staticmethod
    def _distance(a, b) -> float:
        return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5

    def _log(self, message: str) -> None:
        if self.log is not None:
            self.log.info(message)

    def status(self) -> dict:
        state = super().status()
        state.update(
            {
                "minimap_next": self._minimap_state.next_direction,
                "minimap_player": self._minimap_state.player,
                "minimap_boss": self._minimap_state.boss,
                "door": (
                    (
                        self._chosen_door.x,
                        self._chosen_door.y,
                        self._chosen_door.kind,
                    )
                    if self._chosen_door
                    else None
                ),
                "entering": self._entering,
            }
        )
        return state
