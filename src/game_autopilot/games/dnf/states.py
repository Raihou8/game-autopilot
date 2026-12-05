from __future__ import annotations

from enum import Enum

from ...core.observation import EntityRole, Observation, distance, nearest
from ...core.state_machine import StateMachine
from .config import DnfConfig
from .perception import UiFlag


class GameState(str, Enum):
    LOADING = "loading"
    PLAYING = "playing"
    COMBAT = "combat"
    TRANSITIONING = "transitioning"
    MENU = "menu"
    CARD_FLIP = "card_flip"
    STUCK_RECOVERY = "stuck_recovery"
    DEAD = "dead"


def _flag(flag: UiFlag):
    return lambda obs: flag.value in obs.ui


class _Debouncer:
    """把瞬时观测转成带防抖的布尔量。

    状态机的条件必须是纯函数，但门的检测天生会闪（YOLO 漏帧、
    特效遮挡、走过光柱边缘）。实测 `door_present` 只有 31% 的帧为真，
    一帧漏检就足以让状态机在 playing/transitioning 之间反复横跳 ——
    日志里一秒切了 6~10 次，策略每次刚选好门就被切走，动作被丢弃，
    表现就是「站着不动、不往门走」。

    进入需要连续 `enter_frames` 帧为真，离开需要连续 `exit_frames` 帧为假，
    中间状态保持不变。与 combat 的 enter/exit 防抖同一套思路。
    """

    def __init__(self, enter_frames: int = 3, exit_frames: int = 8):
        self.enter_frames = max(1, int(enter_frames))
        self.exit_frames = max(1, int(exit_frames))
        self._active = False
        self._true_run = 0
        self._false_run = 0

    def __call__(self, present: bool) -> bool:
        if present:
            self._false_run = 0
            self._true_run += 1
            if not self._active and self._true_run >= self.enter_frames:
                self._active = True
        else:
            self._true_run = 0
            self._false_run += 1
            if self._active and self._false_run >= self.exit_frames:
                self._active = False
        return self._active


def _has_enemies(obs: Observation) -> bool:
    return bool(obs.signals.get("enemies"))


def _enemies_visible(obs: Observation) -> bool:
    return obs.has(EntityRole.ENEMY)


def _has_exit(obs: Observation) -> bool:
    return obs.has(EntityRole.EXIT)


def _stuck(obs: Observation) -> bool:
    return bool(obs.signals.get("stuck_detected"))


def build_state_machine(config: DnfConfig) -> StateMachine[GameState]:
    machine: StateMachine[GameState] = StateMachine(GameState.PLAYING)
    menu = _flag(UiFlag.CONTINUE_PROMPT)
    reach = config.dungeon.door_reach_distance

    # 门检测防抖：进房需要连续几帧见到门，离开需要连续多帧都没有门。
    # 用门缓慢离开而不是一帧没门就退出，避免状态机高频抖动。
    exit_debounced = _Debouncer(enter_frames=3, exit_frames=10)

    def exit_stable(obs: Observation) -> bool:
        return exit_debounced(_has_exit(obs))

    def no_enemies_and_exit(obs: Observation) -> bool:
        return not _enemies_visible(obs) and exit_stable(obs)

    def exit_gone(obs: Observation) -> bool:
        return not exit_stable(obs)

    def at_door(obs: Observation) -> bool:
        if obs.player is None:
            return False
        door = nearest(obs.of(EntityRole.EXIT), obs.player.center)
        return door is not None and distance(obs.player.center, door.center) <= reach

    # 菜单/终局界面
    machine.add(GameState.MENU, GameState.PLAYING, lambda obs: not menu(obs) and (_enemies_visible(obs) or _has_exit(obs)), 10)
    machine.add(GameState.MENU, GameState.LOADING, lambda obs: not menu(obs), 5)
    machine.add(GameState.PLAYING, GameState.MENU, menu, 20)
    machine.add(GameState.COMBAT, GameState.MENU, menu, 20)
    machine.add(GameState.TRANSITIONING, GameState.MENU, menu, 20)
    machine.add(GameState.LOADING, GameState.MENU, menu, 20)

    # 战斗
    machine.add(GameState.PLAYING, GameState.COMBAT, _has_enemies, 10)
    machine.add(GameState.COMBAT, GameState.PLAYING, lambda obs: not _has_enemies(obs), 0)

    # 翻牌在阶段 2 与对应流程一起迁移；在此之前不进入该状态，
    # 否则模型对 `brand` 的误检会把循环锁死。
    machine.add(GameState.CARD_FLIP, GameState.MENU, lambda obs: bool(obs.signals.get("card_flip_done")), 0)

    # 卡住恢复
    for source in (GameState.PLAYING, GameState.COMBAT, GameState.TRANSITIONING):
        machine.add(source, GameState.STUCK_RECOVERY, _stuck, 16)
    for target in (GameState.PLAYING, GameState.COMBAT, GameState.TRANSITIONING):
        machine.add(
            GameState.STUCK_RECOVERY,
            target,
            (lambda state: lambda obs: (
                bool(obs.signals.get("recovery_done"))
                and obs.signals.get("stuck_return_state") == state.value
            ))(target),
            0,
        )

    # 房间切换
    # 进入/退出都用防抖后的门信号：门检测天生会闪，用瞬时值会让状态机
    # 一秒切好几次，策略刚选好的门被丢弃，表现为站着不动。
    machine.add(GameState.PLAYING, GameState.TRANSITIONING, no_enemies_and_exit, 5)
    machine.add(GameState.TRANSITIONING, GameState.LOADING, at_door, 5)
    machine.add(GameState.TRANSITIONING, GameState.PLAYING, exit_gone, 0)

    # 加载：用防抖后的门信号，避免门闪一下就误判已进入新房间
    machine.add(
        GameState.LOADING,
        GameState.PLAYING,
        lambda obs: _enemies_visible(obs) or exit_stable(obs),
        0,
    )

    # 死亡
    for source in (GameState.PLAYING, GameState.COMBAT):
        machine.add(source, GameState.DEAD, lambda obs: bool(obs.signals.get("dead")), 30)
    machine.add(
        GameState.DEAD,
        GameState.PLAYING,
        lambda obs: not bool(obs.signals.get("dead")),
        0,
    )

    return machine
