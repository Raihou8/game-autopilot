from __future__ import annotations

import logging
import time

import mss
import numpy as np

from .base import CaptureStats

logger = logging.getLogger(__name__)


class MSSCapture:
    def __init__(self, monitor_index: int = 1, target_fps: int = 60):
        self.monitor_index = monitor_index
        self.target_fps = target_fps
        self._sct = mss.mss()
        self._stats = CaptureStats()
        self._frame_times: list[float] = []

    def capture(self) -> np.ndarray:
        start = time.perf_counter()
        monitor = self._sct.monitors[self.monitor_index]
        image = np.asarray(self._sct.grab(monitor))[:, :, :3]
        self._update_stats(start)
        return image

    def capture_region(self, region: tuple[int, int, int, int]) -> np.ndarray:
        left, top, width, height = region
        start = time.perf_counter()
        monitor = {
            "left": int(left),
            "top": int(top),
            "width": int(width),
            "height": int(height),
        }
        image = np.asarray(self._sct.grab(monitor))[:, :, :3]
        self._update_stats(start)
        return image

    def get_fps(self) -> float:
        return self._stats.fps

    def get_stats(self) -> CaptureStats:
        return self._stats

    def close(self) -> None:
        try:
            if self._sct is not None:
                self._sct.close()
        except Exception:
            pass
        finally:
            self._sct = None

    def _update_stats(self, start: float) -> None:
        now = time.perf_counter()
        self._stats.frame_count += 1
        self._stats.last_capture_time = now - start
        self._frame_times.append(now)
        if len(self._frame_times) > 60:
            self._frame_times.pop(0)
        if len(self._frame_times) >= 2:
            elapsed = self._frame_times[-1] - self._frame_times[0]
            if elapsed > 0:
                self._stats.fps = (len(self._frame_times) - 1) / elapsed

    def __enter__(self) -> "MSSCapture":
        return self

    def __exit__(self, *_):
        self.close()
