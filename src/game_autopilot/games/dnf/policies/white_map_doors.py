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
    # 玩家检测失败时每帧推算的位移（像素）。DNF 跑起来约 300~400 px/s，
    # 30fps 下每帧 10~13px；取 10 偏保守，宁可少算也不要冲过门。
    PLAYER_DEADRECKON_STEP = 10

    # 连续多少帧检不到角色就判定「贴边被裁切」，开始往屏幕中心回撤。
    # 30fps 下 20 帧约 0.67 秒：够久了，再走下去只会越陷越深。
    PLAYER_LOST_FRAMES = 20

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
        # 入口门锁定的宽容半径：门被击退/抖动挪动后仍要认得出来。
        # 原来 40px 太小，挪一点就被当成前进门走过去 = 走进上一个房间。
        self._entrance_lock_radius = 90.0
        # 本房间卡多久后强制重置追踪状态（配合收紧后的换房判定）
        self._room_stuck_timeout = 20.0
        # 玩家检测失败时的航位推算步长（像素/帧）与状态
        self._last_player_point: Optional[tuple[int, int]] = None
        self._player_missing_frames = 0
        self._held_directions: set[Direction] = set()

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
            self._room_anchor = self._player_point(obs)
        self._remember_entrance(obs)

        # 先更新角色位置（含"检测不到就推算"），再判断是否需要回撤。
        # 顺序不能反：回撤分支若在 `_player_point` 之前返回，
        # 角色重新检出后计数也不会归零，会永远卡在回撤里。
        player_now = self._player_point(obs)
        if self._player_lost_too_long():
            # 贴边被裁切后，任何基于"角色位置"的决策都会越走越偏，
            # 先拉回屏幕内再继续找门。
            return self._recenter_actions()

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
                candidates or doors, expected, player_now
            )
            if self._chosen_door is not None:
                self._no_door_logged = False
                self._log(
                    f"选门：{self._chosen_door.kind}@"
                    f"({self._chosen_door.x},{self._chosen_door.y}) "
                    f"期望方向={expected}"
                    + (
                        f" 入口门@({self._came_from.x},{self._came_from.y})"
                        if self._came_from is not None
                        else " 入口未锁定"
                    )
                )
            elif doors:
                self._log(
                    "没有可选前进门（%d 个门全是入口/已失败）：入口=%s 方向=%s",
                    len(doors),
                    f"({self._came_from.x},{self._came_from.y})"
                    if self._came_from is not None
                    else "未锁定",
                    expected,
                )

        door = self._chosen_door
        if door is None:
            if now - self._room_started_at < self._door_wait:
                return [Stop()]
            # 只剩入口门（或压根没门）时，绝不能按小地图方向盲冲：
            # 问号不可见时 next_direction 退化成 BOSS 方向，而 BOSS 可能在身后，
            # 盲冲就会走进上一个房间 —— 这是「越走越远、问号彻底消失」的根源。
            direction = self._safe_search_direction(expected)
            if direction is None:
                if not self._no_door_logged:
                    self._log("没有可用前进门，且后方是入口：原地等待门刷新")
                    self._no_door_logged = True
                return [Stop()]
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

        player = player_now
        if self._at_door(player, door):
            self._entering = True
            self._enter_started_at = now
            self._log(f"到达门前，等待进下一间：{door.kind}@({door.x},{door.y})")
            return [Stop()]

        # 玩家检测失败时按推算位置决策，必须记下来：否则口径不一致，
        # 会一直朝"假位置"和门之间的方向走。
        if self._player_missing_frames > 0:
            self._log(
                "玩家未检出（第 %d 帧），按推算位置 (%d,%d) 接近门 (%d,%d)",
                self._player_missing_frames,
                player[0],
                player[1],
                door.x,
                door.y,
            )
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

        player = self._player_point(obs)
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
        # 身后的门（刚进来的入口）永远不作为前进目标。只剩它时返回 None，
        # 交给 `_safe_search_direction` 决定等门还是原地搜索；
        # 绝不能退而选它——走过去就是回到已刷过的房间，问号随即消失。
        forward = [door for door in doors if not self._is_entrance(door)]
        if not forward:
            return None
        return choose_door(forward, expected, player)

    def _safe_search_direction(self, expected: Optional[str]) -> Optional[str]:
        """盲走方向：禁止朝入口门所在的那一侧走。

        只拦「正对入口」的方向。反方向（远离入口）是安全的，
        原来把 `_opposite(entry)` 也一起拦掉，等于连"离开入口"都不许。
        """
        if not expected:
            return None
        entry = self._entry_side()
        if entry is None:
            return expected
        if expected == entry:
            return None
        return expected

    def _remember_entrance(self, obs) -> None:
        """确定「来时的门」并锁死，避免走进上一个房间。

        白图是单向推进：走进身后那扇门 = 回到已刷过的房间 = 问号消失。
        所以入口门必须在进房时一次定死，之后任何情况下都不再作为前进目标。

        判定依据是**进门方向**（`_last_travel_direction`），不是「离锚点最近」：
        角色进房后可能先往房间中央走一段，此时最近的门往往是前进门，
        用最近距离去猜会把前进门当成入口门，直接导致走进上一个房间。
        """
        if self._came_from is not None or not self._doors:
            return

        anchor = self._room_anchor or self._player_point(obs)
        entry_side = self._entry_side()

        if entry_side is None:
            # 没有进门方向时**不要**凭"离锚点最近"认定入口：
            # 刚进房时角色常站在房间中央，最近的门往往是唯一的/前进的那扇，
            # 把它当成入口会导致「没有可选前进门」，角色原地不动。
            # 宁可不锁定入口，也不要锁错。
            self._log("没有进门方向，暂不锁定入口门")
            return

        # 进门方向的反向侧就是入口门所在的一侧。
        side_doors = [
            door for door in self._doors if self._on_side(door, anchor, entry_side)
        ]
        if not side_doors:
            return
        self._came_from = min(
            side_doors,
            key=lambda door: entity_distance((door.x, door.y), anchor),
        )

    def _entry_side(self) -> Optional[str]:
        """入口门位于角色的哪一侧。

        `_previous_direction` 在 `_on_enter_loading` 里由进门方向取反得到，
        本身就是「入口所在的侧」，直接用即可，不要再取反一次。
        当前房间内也走动过时 `_last_travel_direction` 会更新，
        但它描述的是本房间内的移动，不能用来判断入口。
        """
        return self._previous_direction

    @staticmethod
    def _on_side(door: Door, anchor, side: str) -> bool:
        """门是否位于锚点的某一侧（用一半房间宽度做宽容差）。"""
        if side == "left":
            return door.x <= anchor[0]
        if side == "right":
            return door.x >= anchor[0]
        if side == "up":
            return door.y <= anchor[1]
        return door.y >= anchor[1]

    def _is_entrance(self, door: Door) -> bool:
        """入口门：只要在同一侧且距离在房间量级内，就永远排除。

        原来用 40px 死判定，门被击退/抖动挪一点就不再算入口门，
        于是它被当成前进门走过去——这是「走进上一个房间」的直接原因。
        """
        if self._came_from is None:
            return False
        return (
            self._distance((door.x, door.y), (self._came_from.x, self._came_from.y))
            <= self._entrance_lock_radius
        )

    def _at_door(self, player, door: Door) -> bool:
        """是否已经站到门前（能踩进传送圈）。

        门是竖直光柱，`door.y` 是光柱底边（地面）。**不能**用"角色落在光柱框
        的纵向范围内"当判定：光柱高 100~150px，角色站在光柱顶端附近也会
        满足，于是离门还很远就判成"到了"，停在原地等进门超时。
        实测截图：角色 y=410、门脚 y=475，差 65px 却被判到位。

        正确做法是两边都必须真的够近：水平贴近中轴，纵向贴近门脚地面。
        """
        dx = abs(player[0] - door.x)
        if dx > self._enter_radius:
            return False
        target_y = door.y - self._foot_offset
        return abs(player[1] - target_y) <= self._enter_vertical_tolerance

    def _player_point(self, obs) -> tuple[int, int]:
        """角色位置：检测得到就用检测值，否则用上一帧位置推算。

        **不能用 `obs.player_point()` 的屏幕中心兜底。**
        角色跑到屏幕边缘时会被裁切，YOLO 检不到；此时屏幕中心兜底会让
        策略以为角色在画面正中，于是"门在右边"的结论永远成立，
        一直按右把角色推得更靠边，再也回不来 —— 这是「一直往右、
        门明明在下面」的直接原因。

        航位推算：小地图蓝色小人只给房间级信息，所以这里用「上一帧位置
        + 当前按住的方向」推算。误差会累积，但远好于跳到屏幕中心。
        """
        if obs.player is not None:
            self._last_player_point = obs.player.center
            self._player_missing_frames = 0
            return self._last_player_point

        self._player_missing_frames += 1
        width, height = obs.screen
        if self._last_player_point is None:
            # 从未见过角色：只能用屏幕中心开局一次，之后靠推算
            self._last_player_point = (width // 2, height // 2)
            return self._last_player_point

        x, y = self._last_player_point
        step = self.PLAYER_DEADRECKON_STEP
        for direction in self._held_directions:
            if direction == Direction.LEFT:
                x -= step
            elif direction == Direction.RIGHT:
                x += step
            elif direction == Direction.UP:
                y -= step
            elif direction == Direction.DOWN:
                y += step
        x = max(0, min(int(width), int(x)))
        y = max(0, min(int(height), int(y)))
        self._last_player_point = (x, y)
        return self._last_player_point

    def _player_lost_too_long(self) -> bool:
        """玩家长时间检不到 = 已经贴到屏幕边缘被裁切了。"""
        return self._player_missing_frames >= self.PLAYER_LOST_FRAMES

    def _recenter_actions(self) -> list[Action]:
        """把角色往屏幕中心拉回来。

        角色贴边被裁切后检不到，若继续朝原来的方向走会越陷越深；
        先朝屏幕中心方向走一小段，等重新检出角色再恢复导航。
        """
        if self._last_player_point is None:
            return [Stop()]
        width = 1067
        height = 600
        x, y = self._last_player_point
        dx = width // 2 - x
        dy = height // 2 - y
        if abs(dx) >= abs(dy) and abs(dx) > 40:
            direction = "left" if dx < 0 else "right"
        elif abs(dy) > 40:
            direction = "down" if dy > 0 else "up"
        else:
            self._held_directions.clear()
            return [Stop()]
        self._held_directions = {self._direction(direction)}
        self._log(
            "玩家已连续 %d 帧未检出（贴屏幕边缘），向屏幕中心回撤：%s",
            self._player_missing_frames,
            direction,
        )
        return [Move(self._direction(direction))]

    def _move_to_door_actions(self, player, door: Door) -> list[Action]:
        """朝门移动：先走差距大的那个轴，两个轴都接近了才停。

        两处必须改掉的老写法：

        1. 原来固定「先对齐 x 再对齐 y」。门在正下方时 dy 远大于 dx，
           先横向微调毫无意义，还会因为贴屏幕边缘走不动而彻底卡住。
        2. 原来 x 判定用 `_enter_radius`（26px）死磕，一旦角色被屏幕边缘
           挡住（dx 永远降不到 26 以下），就永远停留在这个分支。
           这里用「本轴还剩多少」判定，并给 x 一个可推进的余地。

        纵向阈值仍用 `_enter_vertical_tolerance`：角色中心与门脚之间
        天然差 `foot_offset`（45px），用 26px 会永远判未到达。
        """
        target_y = door.y - self._foot_offset
        dx = door.x - player[0]
        dy = target_y - player[1]

        x_done = abs(dx) <= self._enter_radius
        y_done = abs(dy) <= self._enter_vertical_tolerance
        if x_done and y_done:
            return [Stop()]

        # 先解决差距更大的轴；相等时优先横向（白图以横向推进为主）。
        use_x = (not x_done) and (y_done or abs(dx) >= abs(dy))
        if use_x:
            direction = "left" if dx < 0 else "right"
            self._last_travel_direction = direction
            return [Move(self._direction(direction), abs(dx))]

        direction = "down" if dy > 0 else "up"
        self._last_travel_direction = direction
        # 纵向单步别一次按太久，很容易冲过光柱
        return [Move(self._direction(direction), min(abs(dy), 60.0))]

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
            # 只有「确认穿过了门」才算换房间。
            #
            # 小地图上的蓝色小人只标记所在房间，格内只有几像素抖动；
            # 原来只要位移超过 12px 就当成换房并 `_reset_room_state()`，
            # 结果一格内抖动被反复误判，入口门锁、门追踪、路径状态被
            # 每秒清空好几次 —— 入口锁失效后就会走进上一个房间。
            # 实测日志里一秒内触发 5 次，所以这个判定必须收紧。
            moved = self._distance(cell, self._last_player_cell)
            # 房间级位移才算换房：格内抖动只有几像素，房间间距是整格。
            # 这个阈值远大于抖动、明显小于格距，所以既能过滤噪声，
            # 又不会漏掉「确实换房但没走门」的情况（例如被拉进下一间）。
            room_scale = max(self._room_change_radius * 4.0, 24.0)
            confirmed = moved > room_scale
            # 兜底：长时间困在本房间（门一直没找到/反复失败）时强制重来一次，
            # 否则收紧阈值后可能永远不重置，卡住就出不来了。
            stuck_here = now - self._room_started_at > self._room_stuck_timeout
            if not confirmed and stuck_here and self._chosen_door is None:
                self._log("长时间没找到前进门，重置本房间追踪状态重试")
                anchor = self._room_anchor
                self._reset_room_state()
                self._room_anchor = anchor
                self._room_started_at = now
                confirmed = False
            if confirmed:
                self._log(
                    f"确认进入新房间 {self._last_player_cell} -> {cell}"
                )
                self._last_player_cell = cell
                self._room_started_at = now
                # 换房才重置：这才是入口门该重新确定的时机
                self._reset_room_state()
                if self._last_travel_direction:
                    self._previous_direction = self._opposite(
                        self._last_travel_direction
                    )
                self._last_travel_direction = None
            else:
                # 格内微动只更新位置，不动房间状态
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
