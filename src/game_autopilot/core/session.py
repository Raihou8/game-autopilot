from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Callable

from .observation import Observation
from .types import Frame

if TYPE_CHECKING:
    from .capture.base import ScreenSource
    from .capture.window import GameWindow
    from .ports import GameIO
    from .vision.base import Detector
    from .vision.ocr import OcrEngine


@dataclass(frozen=True)
class Services:
    window: "GameWindow"
    capture: "ScreenSource"
    detector: "Detector | None" = None
    ocr: "OcrEngine | None" = None


class Timers:
    """由帧时钟驱动的非阻塞计时器。"""

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        self._deadlines: dict[str, float] = {}
        self._starts: dict[str, float] = {}

    def wait(self, tag: str, seconds: float) -> None:
        now = self._clock()
        self._starts[tag] = now
        self._deadlines[tag] = now + seconds

    def ready(self, tag: str) -> bool:
        deadline = self._deadlines.get(tag)
        return deadline is None or self._clock() >= deadline

    def elapsed(self, tag: str) -> float:
        start = self._starts.get(tag)
        return 0.0 if start is None else self._clock() - start

    def clear(self, tag: str | None = None) -> None:
        if tag is None:
            self._deadlines.clear()
            self._starts.clear()
        else:
            self._deadlines.pop(tag, None)
            self._starts.pop(tag, None)


class WorkflowStatus(str, Enum):
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


@dataclass(frozen=True)
class WorkflowPolicy:
    priority: int = 0
    timeout: float | None = None
    max_attempts: int = 1
    cooldown: float = 0.0


@dataclass
class StepContext:
    frame: Frame
    obs: Observation
    state: str
    services: Services
    io: "GameIO"
    timers: Timers
    log: logging.Logger
    stop_requested: bool = False
    stop_reason: str = ""

    def request_stop(self, reason: str) -> None:
        self.stop_requested = True
        self.stop_reason = reason

    def with_observation(self, obs: Observation) -> "StepContext":
        return StepContext(
            frame=self.frame,
            obs=obs,
            state=self.state,
            services=self.services,
            io=self.io,
            timers=self.timers,
            log=self.log,
            stop_requested=self.stop_requested,
            stop_reason=self.stop_reason,
        )
