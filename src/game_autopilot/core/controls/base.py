from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass
class InputConfig:
    humanize: bool = True
    random_delay_range: tuple[float, float] = (0.02, 0.08)
    mouse_speed: float = 0.2
    smooth_mouse: bool = True


class KeyboardBackend(Protocol):
    def press(self, key: str) -> None: ...
    def release(self, key: str) -> None: ...
