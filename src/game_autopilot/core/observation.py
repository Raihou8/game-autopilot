from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Iterable, Mapping, Sequence

from .types import BBox, Direction, Point, Size


class EntityRole(str, Enum):
    ENEMY = "enemy"
    NPC = "npc"
    PICKUP = "pickup"
    EXIT = "exit"
    PLAYER = "player"
    UI = "ui"


@dataclass(frozen=True)
class Entity:
    label: str
    role: EntityRole
    confidence: float
    bbox: BBox
    center: Point
    size: Size

    @property
    def width(self) -> int:
        return self.size[0]

    @property
    def height(self) -> int:
        return self.size[1]

    @property
    def area(self) -> int:
        return self.width * self.height

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "role": self.role.value,
            "confidence": round(self.confidence, 4),
            "center": list(self.center),
            "size": list(self.size),
        }


@dataclass(frozen=True)
class Observation:
    frame_index: int = 0
    screen: Size = (0, 0)
    player: Entity | None = None
    entities: Mapping[EntityRole, tuple[Entity, ...]] = field(default_factory=dict)
    ui: frozenset[str] = frozenset()
    raw: Mapping[str, tuple[Entity, ...]] = field(default_factory=dict)
    signals: Mapping[str, object] = field(default_factory=dict)

    def of(self, role: EntityRole) -> tuple[Entity, ...]:
        return tuple(self.entities.get(role, ()))

    def has(self, role: EntityRole) -> bool:
        return bool(self.entities.get(role))

    def first(self, label: str, role: EntityRole | None = None) -> Entity | None:
        pool = self.of(role) if role is not None else (
            entity for items in self.entities.values() for entity in items
        )
        for entity in pool:
            if entity.label == label:
                return entity
        return None

    def player_point(self) -> Point:
        if self.player is not None:
            return self.player.center
        return self.screen[0] // 2, self.screen[1] // 2

    def with_signals(self, **signals: object) -> "Observation":
        merged = dict(self.signals)
        merged.update(signals)
        return replace(self, signals=merged)


def distance(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def nearest(entities: Iterable[Entity], origin: Point) -> Entity | None:
    best = None
    best_distance = float("inf")
    for entity in entities:
        current = distance(entity.center, origin)
        if current < best_distance:
            best = entity
            best_distance = current
    return best


def edge_gap(origin: Point, target: Entity) -> tuple[float, float]:
    dx = target.center[0] - origin[0]
    dy = target.center[1] - origin[1]
    gap_x = max(0.0, abs(dx) - target.width / 2.0) * (1 if dx >= 0 else -1)
    gap_y = max(0.0, abs(dy) - target.height / 2.0) * (1 if dy >= 0 else -1)
    return gap_x, gap_y


def direction_towards(origin: Point, target: Point, deadzone: float = 0.0) -> Direction | None:
    dx = target[0] - origin[0]
    dy = target[1] - origin[1]
    if abs(dx) >= abs(dy):
        if abs(dx) <= deadzone:
            return None
        return Direction.RIGHT if dx > 0 else Direction.LEFT
    if abs(dy) <= deadzone:
        return None
    return Direction.DOWN if dy > 0 else Direction.UP


def in_normalized_region(point: Point, region: Sequence[float], screen: Size) -> bool:
    if len(region) != 4:
        return False
    x, y, w, h = region
    left = x * screen[0]
    top = y * screen[1]
    right = left + w * screen[0]
    bottom = top + h * screen[1]
    return left <= point[0] <= right and top <= point[1] <= bottom
