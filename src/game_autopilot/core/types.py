from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TypeAlias

import numpy as np

Point: TypeAlias = tuple[int, int]
Size: TypeAlias = tuple[int, int]
BBox: TypeAlias = tuple[int, int, int, int]


class Direction(str, Enum):
    LEFT = "left"
    RIGHT = "right"
    UP = "up"
    DOWN = "down"

    @property
    def opposite(self) -> "Direction":
        return {
            Direction.LEFT: Direction.RIGHT,
            Direction.RIGHT: Direction.LEFT,
            Direction.UP: Direction.DOWN,
            Direction.DOWN: Direction.UP,
        }[self]

    @property
    def is_horizontal(self) -> bool:
        return self in (Direction.LEFT, Direction.RIGHT)

    @property
    def label(self) -> str:
        return {
            Direction.LEFT: "左",
            Direction.RIGHT: "右",
            Direction.UP: "上",
            Direction.DOWN: "下",
        }[self]


@dataclass(frozen=True)
class Rect:
    left: int
    top: int
    width: int
    height: int

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height

    @property
    def size(self) -> Size:
        return self.width, self.height

    def as_region(self) -> tuple[int, int, int, int]:
        return self.left, self.top, self.width, self.height

    @classmethod
    def from_ltrb(cls, left: int, top: int, right: int, bottom: int) -> "Rect":
        return cls(int(left), int(top), int(right - left), int(bottom - top))


@dataclass(frozen=True)
class Frame:
    image: np.ndarray
    index: int
    captured_at: float

    @property
    def size(self) -> Size:
        height, width = self.image.shape[:2]
        return int(width), int(height)
