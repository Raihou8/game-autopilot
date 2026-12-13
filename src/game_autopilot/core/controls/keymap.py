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
