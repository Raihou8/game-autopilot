from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from ..types import Direction


@dataclass(frozen=True)
class Ability:
    id: str
    keys: tuple[str, ...]
    cooldown: float
    labels: frozenset[str] = frozenset()
    max_per_trigger: int = 1
    # 技能演出（前摇+后摇）的大致秒数。这段时间角色被锁住、方向键无效，
    # 调度器用它来决定「下一次技能最早什么时候可以放」，
    # 也用来让策略在这期间不要反复下发移动指令。
    cast_time: float = 0.0


@dataclass(frozen=True)
class KeyMap:
    move: Mapping[Direction, str]
    attack: str
    ui: Mapping[str, str] = field(default_factory=dict)
    jump: str | None = None
    abilities: tuple[Ability, ...] = ()

    def move_key(self, direction: Direction) -> str:
        return self.move[direction]

    def resolve(self, semantic: str) -> str:
        key = self.ui.get(semantic)
        if key is None:
            raise KeyError(f"unknown ui key: {semantic}")
        return key
