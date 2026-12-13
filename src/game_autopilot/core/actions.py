from __future__ import annotations

from dataclasses import dataclass
from typing import Union

from .types import Direction, Point


@dataclass(frozen=True)
class Stop:
    """释放方向键。"""


@dataclass(frozen=True)
class Move:
    direction: Direction
    distance: float | None = None


@dataclass(frozen=True)
class Attack:
    """技能优先、普攻兜底。"""


@dataclass(frozen=True)
class UseAbility:
    count: int = 1


@dataclass(frozen=True)
class Press:
    """语义键名，由 KeyMap 解析为实际按键。"""

    key: str


@dataclass(frozen=True)
class Click:
    point: Point
    double: bool = False


Action = Union[Stop, Move, Attack, UseAbility, Press, Click]


def action_to_dict(action: Action) -> dict:
    if isinstance(action, Stop):
        return {"kind": "stop"}
    if isinstance(action, Move):
        return {"kind": "move", "dir": action.direction.value, "distance": action.distance}
    if isinstance(action, Attack):
        return {"kind": "attack"}
    if isinstance(action, UseAbility):
        return {"kind": "ability", "count": action.count}
    if isinstance(action, Press):
        return {"kind": "press", "key": action.key}
    if isinstance(action, Click):
        return {"kind": "click", "x": action.point[0], "y": action.point[1], "double": action.double}
    return {"kind": type(action).__name__}
