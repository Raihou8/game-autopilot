from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Protocol

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class CaptureStats:
    frame_count: int = 0
    fps: float = 0.0
    last_capture_time: float = 0.0


class ScreenSource(Protocol):
    def capture(self) -> np.ndarray: ...
    def capture_region(self, region: tuple[int, int, int, int]) -> np.ndarray: ...
    def get_fps(self) -> float: ...
    def close(self) -> None: ...


def create_screen_source(
    backend: str = "mss", monitor_index: int = 1, target_fps: int = 30
) -> ScreenSource:
    backend = backend.lower()
    if backend == "dxgi":
        try:
            from .dxgi import DXGICapture

            return DXGICapture(monitor_index=monitor_index, target_fps=target_fps)
        except Exception as error:
            logger.warning("DXGI 捕获不可用（%s），回退到 mss", error)
        backend = "mss"
    if backend == "mss":
        from .mss import MSSCapture

        return MSSCapture(monitor_index=monitor_index, target_fps=target_fps)
    raise ValueError(f"不支持的捕获后端：{backend}")
