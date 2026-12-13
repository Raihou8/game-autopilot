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
    machine.add(GameState.PLAYING, GameState.TRANSITIONING, lambda obs: not _enemies_visible(obs) and _has_exit(obs), 5)
    machine.add(GameState.TRANSITIONING, GameState.LOADING, at_door, 5)
    machine.add(GameState.TRANSITIONING, GameState.PLAYING, lambda obs: not _has_exit(obs), 0)

    # 加载
    machine.add(GameState.LOADING, GameState.PLAYING, lambda obs: _enemies_visible(obs) or _has_exit(obs), 0)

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
