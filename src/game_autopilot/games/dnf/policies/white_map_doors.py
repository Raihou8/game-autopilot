"""白图-门导航策略（生命巡礼/风暴逆鳞）。

白图有两种导航方式，由 `white_map.navigation` 选择：
- rooms：房间推进 + 路径规划（普通白图）；
- doors：本策略，按小地图方向找门进门。

规则来自实机：
1. 小地图蓝色标记 = 当前角色所在房间；
2. 闪烁的问号 = 下一个要进入的房间，按它相对角色房间的方位选方向；
3. 红色牛头 = BOSS 房间，问号不可用时按牛头方向推进；
4. 技能栏会挡住下方的门，所以下一间在下方时先按下键走到房间最底部，
   把门露出来再让模型识别；
5. 门默认用 YOLO 的 `door` 类（实测 61 帧标注召回 100%），颜色检测仅兜底。

战斗部分直接复用 AbyssPolicy（目标选择/追击/技能/普攻）。
"""

from __future__ import annotations

from typing import List, Optional

from ....core.actions import Action, Move, Stop
from ....core.observation import EntityRole, distance as entity_distance
from ....core.session import StepContext
from ....core.types import Direction
from ..config import DnfConfig
from ..nav.doors import Door, DoorPortalDetector, choose_door, doors_from_entities
from ..nav.minimap import MinimapParser, MinimapState
from ..states import GameState
from .abyss import AbyssPolicy


class WhiteMapDoorPolicy(AbyssPolicy):
    def __init__(self, config: DnfConfig, combat, session, log):
        super().__init__(config, combat, session, log)
        settings = config.white_map
        log.info("白图导航：doors（小地图 + 门）")
        self.minimap = MinimapParser(
            region=settings.minimap.region,
            question_template=settings.minimap.question_template,
            question_threshold=settings.minimap.question_threshold,
        )
        self.door_detector = DoorPortalDetector(
            stable_frames=settings.door.stable_frames,
            window_frames=settings.door.window_frames,
            stability_radius=settings.door.stability_radius,
        )
        self._door_source = settings.door.source
        self._door_confidence = settings.door.confidence
        self._door_merge = settings.door.merge_radius
        self._minimap_interval = settings.minimap.interval
        self._minimap_timeout = settings.minimap.timeout
        self._room_change_radius = settings.minimap.room_change_radius
        self._door_wait = settings.door.wait_seconds
        self._track_radius = settings.door.track_radius
        self._enter_radius = settings.enter.radius
        self._enter_vertical_tolerance = settings.enter.vertical_tolerance
        self._enter_timeout = settings.enter.timeout
        self._foot_offset = settings.enter.foot_offset
        self._vertical_scout = settings.enter.vertical_scout
        self._scout_step = settings.enter.vertical_scout_step
        self._scout_timeout = settings.enter.vertical_scout_timeout
        self._scout_settle = settings.enter.vertical_scout_settle
        self._search_step = 60.0

        self._minimap_state = MinimapState()
        self._last_minimap_at = 0.0
        self._minimap_lost_at: Optional[float] = None
        self._minimap_fallback_logged = False
        self._no_door_logged = False
        self._path_logged = False
        self._last_player_cell: Optional[tuple] = None
        self._room_started_at = 0.0
        self._doors: List[Door] = []
        self._chosen_door: Optional[Door] = None
        self._came_from: Optional[Door] = None
        self._room_anchor: Optional[tuple] = None
        self._failed_doors: List[tuple] = []
        self._entering = False
        self._enter_started_at = 0.0
        self._last_travel_direction: Optional[str] = None
        self._previous_direction: Optional[str] = None
        self._scout_direction: Optional[str] = None
        self._scout_started_at = 0.0
        self._scout_last_y: Optional[float] = None
        self._scout_still = 0
        self._scout_done = False
        self._scout_settled_at = 0.0
        self._scout_finished = False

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
        # 进入下一间：记住来时的方向，反向就是身后的门。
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
        self._came_from = None
        self._room_anchor = None
        self._failed_doors = []
        self._entering = False
        self._enter_started_at = 0.0
        self._no_door_logged = False
        self._minimap_fallback_logged = False
        self._path_logged = False
        self._scout_direction = None
        self._scout_started_at = 0.0
        self._scout_last_y = None
        self._scout_still = 0
        self._scout_done = False
        self._scout_settled_at = 0.0
        self._scout_finished = False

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
            anchor = self._room_anchor
            self._reset_room_state()
            # 清房不是换房：入口点保留，用来识别身后的门。
            self._room_anchor = anchor
            self._last_travel_direction = None

        self._refresh_minimap(ctx, now)
        if (
            self._minimap_lost_at is not None
            and now - self._minimap_lost_at > self._minimap_timeout
            and not self._minimap_fallback_logged
        ):
            self._log("小地图持续不可用，改为只按门推进")
            self._minimap_fallback_logged = True
        doors = self._collect_doors(obs, image)
        expected = self._next_direction()

        if doors:
            self._doors = doors

        if self._chosen_door is not None:
            matched = self._nearest_door(doors or self._doors, self._chosen_door)
            if matched is not None:
                self._chosen_door = matched
        if obs.player is not None and self._room_anchor is None:
            self._room_anchor = obs.player_point()
        self._remember_entrance(obs)

        if not self._path_logged:
            self._log(
                "小地图方向：%s（%s，问号=%s 分数=%.2f）",
                expected or "未知",
                self._minimap_state.reason or "未解析",
                self._minimap_state.question,
                self._minimap_state.question_score,
            )
            self._path_logged = True

        # 上/下方门可能被底部的技能栏挡住：先沿该方向走到房间边缘，
        # 把门露出来再让模型识别，不能直接选一扇侧面门。
        if (
            self._chosen_door is None
            and not self._scout_finished
            and self._scout_actions_enabled(expected)
        ):
            scout = self._scout_actions(expected, obs, now)
            if scout is not None:
                return scout

        if self._chosen_door is None:
            candidates = [door for door in doors if not self._is_failed(door)]
            self._chosen_door = self._pick_door(
                candidates or doors, expected, obs.player_point()
            )
            if self._chosen_door is not None:
                self._no_door_logged = False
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
            if not self._no_door_logged:
                self._log(f"没有稳定门，按方向 {direction} 搜索")
                self._no_door_logged = True
            if direction in ("left", "right"):
                return [Move(self._direction(direction))]
            return [Move(self._direction(direction), self._search_step)]

        if self._entering:
            if now - self._enter_started_at < self._enter_timeout:
                return [Stop()]
            self._log("踩门后超时未换房间，放弃这扇门重找")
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

    # ---------- 门口的上下排查 ----------

    def _scout_actions_enabled(self, expected: Optional[str]) -> bool:
        return bool(self._vertical_scout and expected in ("up", "down"))

    def _scout_actions(self, expected: Optional[str], obs, now: float):
        """下一间在上/下方时，沿该方向走到房间边缘，把被挡住的门露出来。

        返回动作表示“正在排查”，返回 None 表示排查结束、交给普通搜索。
        """
        if not self._scout_actions_enabled(expected):
            return None
        if self._scout_direction != expected:
            self._scout_direction = expected
            self._scout_started_at = now
            self._scout_last_y = None
            self._scout_still = 0
            self._scout_done = False
            self._scout_finished = False

        if self._scout_done:
            if now - self._scout_settled_at >= self._scout_settle:
                self._scout_finished = True
                return None
            return [Stop()]

        player = obs.player_point()
        y = float(player[1])
        if self._scout_last_y is not None and abs(y - self._scout_last_y) < 1.5:
            self._scout_still += 1
        else:
            self._scout_still = 0
        self._scout_last_y = y

        reached_edge = (
            self._scout_still >= 3
            or now - self._scout_started_at > self._scout_timeout
        )
        if reached_edge:
            self._scout_done = True
            self._scout_settled_at = now
            self._log("已走到房间%s边缘，等待门刷新", "下" if expected == "down" else "上")
            return [Stop()]
        self._last_travel_direction = expected
        return [Move(self._direction(expected), self._scout_step)]

    # ---------- 门 ----------

    def _collect_doors(self, obs, image) -> List[Door]:
        doors: List[Door] = []
        if self._door_source in ("model", "both"):
            doors = doors_from_entities(
                obs.of(EntityRole.EXIT),
                min_confidence=self._door_confidence,
                merge_radius=self._door_merge,
            )
        if not doors and self._door_source in ("hsv", "both"):
            doors = self.door_detector.detect(image, stable=True)
        return doors

    def _pick_door(
        self, doors: List[Door], expected: Optional[str], player
    ) -> Optional[Door]:
        if not doors:
            return None
        # 身后那扇门（刚进来的入口）不作为前进目标；只剩它时宁可继续朝
        # 期望方向找门，也不要原路折返（白图是单向推进，折返会来回打转）。
        forward = [door for door in doors if not self._is_entrance(door)]
        if not forward:
            return None
        return choose_door(forward, expected, player)

    def _remember_entrance(self, obs) -> None:
        """离房间入口点最近的门就是入口，记下来避免原地折返。"""
        if self._came_from is not None or not self._doors:
            return
        anchor = self._room_anchor or obs.player_point()
        nearest = min(
            self._doors,
            key=lambda door: entity_distance((door.x, door.y), anchor),
        )
        if entity_distance((nearest.x, nearest.y), anchor) <= 120.0:
            self._came_from = nearest

    def _is_entrance(self, door: Door) -> bool:
        if self._came_from is None:
            return False
        return self._distance((door.x, door.y), (self._came_from.x, self._came_from.y)) < 40.0

    def _at_door(self, player, door: Door) -> bool:
        dx = abs(player[0] - door.x)
        target_y = door.y - self._foot_offset
        dy = abs(player[1] - target_y)
        return (
            dx <= self._enter_radius
            and dy <= self._enter_vertical_tolerance
        )

    def _move_to_door_actions(self, player, door: Door) -> list[Action]:
        # 先对齐 x，再对齐门脚地面 y（角色中心比脚底高 foot_offset）。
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

    def _nearest_door(self, doors, chosen: Door) -> Optional[Door]:
        best = None
        best_distance = self._track_radius
        for door in doors:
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
                self._log(f"小地图不可用：{state.reason}")
            return
        if self._minimap_lost_at is not None:
            self._log("小地图已恢复")
            self._minimap_fallback_logged = False
        self._minimap_lost_at = None

        cell = state.player_cell or state.player
        if self._last_player_cell is None:
            self._last_player_cell = cell
            self._room_started_at = now
        elif cell is not None:
            # 踩门后必须等小地图标记变化才算真的进下一间；
            # 平时走动时标记也会小幅移动，用更大的阈值避免误重置。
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

        # 方向短暂丢失（问号闪烁的暗帧/角色标记被特效盖住）时保留上一次有效方向。
        if (
            state.next_direction is not None
            or self._minimap_state.next_direction is None
        ):
            self._minimap_state = state

    def _next_direction(self) -> Optional[str]:
        state = self._minimap_state
        if state.next_direction:
            return state.next_direction
        if self._previous_direction:
            return self._previous_direction
        return None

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

    def _log(self, message: str, *args) -> None:
        if self.log is not None:
            self.log.info(message, *args)

    def status(self) -> dict:
        state = super().status()
        state.update(
            {
                "minimap_next": self._minimap_state.next_direction,
                "minimap_player": self._minimap_state.player,
                "minimap_question": self._minimap_state.question,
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
