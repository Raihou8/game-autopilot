from __future__ import annotations

import time
from typing import Callable, Optional

from ....core.actions import Action, Attack, Move, Stop, Turn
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

        # 角色当前朝向。DNF 的技能朝朝向释放，推进时默认朝右。
        # None = 尚未确定，第一次战斗时由目标方向推算。
        self._facing: Optional[Direction] = None
        # 横向差距小于此值时不转身：贴脸时左右都可能命中，来回转身反而丢帧
        self._face_deadzone = 24.0
        # 技能全在冷却时的小幅跑位死区：太小时角色会原地来回抖
        self._follow_deadzone = 40.0

        # 角色最后一次被检出时的屏幕位置，玩家漏检时靠它估算方向。
        # **不能用屏幕中心兜底**：角色常在房间边缘被裁切而漏检，
        # 此时假定它在画面正中，目标相对方向会算反 ——
        # 表现就是「进小怪房先朝反方向跑几步，重新检出后才回头」。
        self._est_player: Optional[tuple[int, int]] = None
        self._est_lost_frames = 0
        self._est_step = 10
        # 最近一次下发的移动方向，供漏检时的航位推算使用
        self._last_move_dir: Optional[Direction] = None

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
        self._facing = None
        self._est_player = None
        self._est_lost_frames = 0
        self._last_move_dir = None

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
            # 画面上还有敌人但没进 COMBAT（检测闪烁、或防抖还没攒够帧）：
            # 不能只 Stop —— 那样角色会站着不动、一刀不放，Boss 战直接卡死。
            # 实测 Boss 检出率约 20%，`enter_frames=2` 几乎永远凑不齐。
            self._room_clear_announced = False
            return self._combat_actions(ctx.obs)

        return self._advance_actions(ctx.obs, ctx.frame.image)

    # ---------- 战斗 ----------

    def _combat_actions(self, obs: Observation) -> list[Action]:
        # 选目标也用推算位置：用屏幕中心会把"最近的怪"选错，
        # 结果去打远处的目标、放掉近处那只。
        target = nearest(obs.of(EntityRole.ENEMY), self._origin(obs))
        if target is None:
            return self._pursue_actions(obs)

        if obs.player is None:
            return self._blind_actions(obs, target)

        # 技能演出期间角色被锁：这时候发 Stop/Attack 都是白费，
        # 而且一放 Stop 就把刚才按住的方向键松掉，演出一结束角色是静止的，
        # 得重新按下才能起步 —— 这是「用了长演出技能后角色跑不起来」的主因。
        if self._skill_busy():
            # 演出期间不要发 Stop（会松开方向键，演出一结束角色静止）。
            # 够得着就保持按住原方向、够不着就继续朝目标跑。
            hold = self._hold_direction(obs, target)
            if hold is not None:
                return [Move(hold)]
            return []

        self._remember(target)
        attack_range = self.combat.get_attack_range()

        if self._in_range(obs, target, attack_range):
            turn = self._turn_actions(obs, target)
            if turn is not None:
                return turn
            # 攻击时**不要发 Stop**：Stop 会松开方向键，速度立刻归零，
            # 下一帧再按又要从走路重新加速。DNF 允许边跑边打，
            # 保持按住方向键角色才能维持跑步动画。
            if self._has_ready_skill():
                return [Attack()]
            # 技能全在冷却：继续跑位，别干站着。
            follow = self._follow_actions(obs, target)
            if follow is not None:
                return follow
            return [Attack()]

        return self._approach_actions(
            obs,
            target,
            int(self.config.combat.approach_threshold),
            clamp_edges=True,
        )

    def _has_ready_skill(self) -> bool:
        checker = getattr(self.combat, "ready_count", None)
        if checker is None:
            return True
        try:
            return int(checker()) > 0
        except Exception:  # noqa: BLE001
            return True

    def _follow_actions(
        self, obs: Observation, target: Entity
    ) -> Optional[list[Action]]:
        """技能冷却期间的小幅跑位：朝目标挪到更合适的输出距离。

        只在横向有明显偏差时才动，避免在原地小幅来回抖。
        """
        origin = self._origin(obs)
        gap_x, gap_y = edge_gap(origin, target)
        threshold = self._follow_deadzone
        if abs(gap_x) <= threshold and abs(gap_y) <= threshold:
            return None

        if abs(gap_x) > threshold:
            direction = Direction.LEFT if gap_x < 0 else Direction.RIGHT
        else:
            direction = Direction.UP if gap_y < 0 else Direction.DOWN

        direction = self._clamp_direction(obs, direction)
        if direction is None:
            return None
        return self._move(direction)

    def _skill_busy(self) -> bool:
        checker = getattr(self.combat, "busy", None)
        if checker is None:
            return False
        try:
            return bool(checker())
        except Exception:  # noqa: BLE001
            return False

    def _hold_direction(
        self, obs: Observation, target: Entity
    ) -> Optional[Direction]:
        """演出期间该保持按住的方向。

        只负责让角色**在演出结束时处于能继续攻击的位置**：
        - 已经在攻击范围内：原地不动（演出本来也动不了，按住方向只会让
          角色贴着 Boss 一直走，表现就是「在 Boss 面前来回走」）；
        - 还没到：朝目标方向按住，演出结束就能接着靠近。
        """
        origin = self._origin(obs)
        gap_x, gap_y = edge_gap(origin, target)

        # 已在可攻击距离内就不要再走了。用攻击范围（而不是更小的技能范围）
        # 判断：只要够得着就该停下来打，不该为了贴脸继续往前蹭。
        if (
            abs(gap_x) <= self.combat.get_attack_range()
            and abs(gap_y) <= self.combat.get_vertical_range()
        ):
            return None

        if abs(gap_x) >= 1:
            return Direction.LEFT if gap_x < 0 else Direction.RIGHT
        if abs(gap_y) >= 1:
            return Direction.UP if gap_y < 0 else Direction.DOWN
        return None

    def _turn_actions(
        self, obs: Observation, target: Entity
    ) -> Optional[list[Action]]:
        """攻击前先把角色转向目标。

        DNF 里普攻和技能都朝**当前朝向**释放，而推进时角色一直朝右。
        原来只判断距离、不判断朝向，怪物在左边或身后时技能就全打空 ——
        表现是「对着空气放技能」，Boss 战能拖到一分钟以上。

        用目标**中心**而不是边缘间隙判断：宽体 Boss 的边缘间距可能很小，
        但中心还在身后，按边缘判会漏转。
        """
        if obs.player is None:
            return None
        dx = target.center[0] - obs.player.center[0]
        if abs(dx) <= self._face_deadzone:
            return None
        wanted = Direction.RIGHT if dx > 0 else Direction.LEFT
        if self._facing == wanted:
            return None
        self._facing = wanted
        if throttle("abyss.turn", 5.0):
            self.log.info(
                "目标在%s，先转身再放技能（dx=%+d）", wanted.label, dx
            )
        return [Stop(), Turn(wanted)]

    def _note_facing(self, direction: Optional[Direction]) -> None:
        if direction in (Direction.LEFT, Direction.RIGHT):
            self._facing = direction

    def _move(self, direction: Direction, distance: float | None = None) -> list[Action]:
        """下发移动并记录，供漏检时的航位推算使用。"""
        self._last_move_dir = direction
        self._note_facing(direction)
        return [Move(direction, distance)]

    def _player_estimate(self, obs: Observation) -> Optional[tuple[int, int]]:
        """角色位置：检出就用真值，漏检就用「上一帧位置 + 按住的方向」推算。

        不能退回屏幕中心：角色贴房间边缘时会被裁切漏检，此时假定它在画面
        正中，目标相对方向会算反 —— 实测表现为「进小怪房先朝反方向跑几步」。
        """
        if obs.player is not None:
            self._est_player = obs.player.center
            self._est_lost_frames = 0
            return self._est_player

        self._est_lost_frames += 1
        if self._est_player is None:
            return None

        x, y = self._est_player
        step = self._est_step
        if self._last_move_dir == Direction.LEFT:
            x -= step
        elif self._last_move_dir == Direction.RIGHT:
            x += step
        elif self._last_move_dir == Direction.UP:
            y -= step
        elif self._last_move_dir == Direction.DOWN:
            y += step
        width, height = obs.screen
        self._est_player = (
            max(0, min(int(width), int(x))),
            max(0, min(int(height), int(y))),
        )
        return self._est_player

    def _blind_actions(self, obs: Observation, target: Entity) -> list[Action]:
        """玩家漏检时的战斗动作。

        方向必须基于**估算的角色位置**，不能用屏幕中心；否则目标在角色
        同一侧也会算成反方向，角色要先跑错方向几帧才纠正。
        """
        now = time.monotonic()
        origin = self._player_estimate(obs)
        if origin is None:
            # 这次战斗还从没见过角色：只能等，绝不能盲按方向
            return [Stop()]

        dx = target.center[0] - origin[0]
        dy = target.center[1] - origin[1]
        in_range = (
            abs(dx) <= self.combat.get_attack_range()
            and abs(dy) <= self.combat.get_vertical_range()
        )

        if in_range:
            if now >= self._next_blind_attack:
                self._next_blind_attack = now + 0.7
                self._remember(target)
                wanted = Direction.RIGHT if dx > 0 else Direction.LEFT
                if abs(dx) > self._face_deadzone and self._facing != wanted:
                    self._facing = wanted
                    return [Stop(), Turn(wanted)]
                return [Stop(), Attack()]
            return [Stop()]

        direction: Optional[Direction] = Direction.RIGHT if dx > 0 else Direction.LEFT
        direction = self._locked_direction(direction, dx)
        direction = self._clamp_direction(obs, direction)
        if direction is None:
            return [Stop()]
        return self._move(direction)

    def _pursue_actions(self, obs: Observation) -> list[Action]:
        if self._last_enemy_center is None:
            return [Stop()]
        if time.monotonic() - self._last_enemy_seen_at > self._target_memory:
            self._clear_target_memory()
            return [Stop()]

        origin = self._player_estimate(obs) or obs.player_point()
        target_x, target_y = self._last_enemy_center
        dx = target_x - origin[0]
        dy = target_y - origin[1]

        attack_range = self.combat.get_attack_range()
        engagement = self.combat.get_engagement_range(self._last_target_label, attack_range)
        vertical = self.combat.get_vertical_range()
        if abs(dx) <= engagement and abs(dy) <= vertical:
            wanted = Direction.RIGHT if dx > 0 else Direction.LEFT
            if abs(dx) > self._face_deadzone and self._facing != wanted:
                self._facing = wanted
                return [Stop(), Turn(wanted)]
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
        return self._move(direction, distance)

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
        return self._move(direction)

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

        gap_x, gap_y = edge_gap(self._origin(obs), target)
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
        # 同样持续按住，不用定时松键（否则只能走路）
        return self._move(direction)

    def _horizontal_approach(
        self, obs: Observation, target: Entity, clamp_edges: bool
    ) -> list[Action]:
        gap_x, _ = edge_gap(self._origin(obs), target)
        if abs(gap_x) < 1:
            return [Stop()]
        direction: Optional[Direction] = self._approach_direction(gap_x)
        direction = self._locked_direction(direction, gap_x)
        if clamp_edges:
            direction = self._clamp_direction(obs, direction)
            if direction is None:
                return [Stop()]
        # 不带距离 = 持续按住。带距离会走 step()（按一下定时松开），
        # 角色只能「慢慢走」，永远进不了跑步动画。
        # 何时停下由策略每帧根据最新间距决定，不需要预设定长。
        return self._move(direction)

    @staticmethod
    def _approach_direction(gap_x: float) -> Direction:
        return Direction.LEFT if gap_x < 0 else Direction.RIGHT

    def _origin(self, obs: Observation) -> tuple[int, int]:
        """计算间距用的角色位置：优先用推算值，绝不退回屏幕中心。"""
        return self._player_estimate(obs) or obs.player_point()

    def _in_range(self, obs: Observation, target: Entity, range_x: float) -> bool:
        gap_x, gap_y = edge_gap(self._origin(obs), target)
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
            "facing": self._facing.value if self._facing else None,
        }
