from __future__ import annotations

import logging
import time
from typing import Optional

import numpy as np

from .base import CaptureStats

logger = logging.getLogger(__name__)

_DETACHED_CAMERAS: list = []


class DXGICapture:
    def __init__(
        self,
        monitor_index: int = 1,
        target_fps: int = 60,
        output_color: str = "BGR",
        first_frame_timeout: float = 1.0,
    ):
        import bettercam

        self.monitor_index = monitor_index
        self.target_fps = target_fps
        self._first_frame_timeout = first_frame_timeout
        self._output_idx = max(monitor_index - 1, 0)
        self._cam = bettercam.create(output_idx=self._output_idx, output_color=output_color)
        if self._cam is None:
            raise RuntimeError(
                f"bettercam 初始化失败（output_idx={self._output_idx}）；"
                "显示器可能不支持 DXGI 桌面复制"
            )
        self._last_frame: Optional[np.ndarray] = None
        self._reused_frames = 0
        self._stats = CaptureStats()
        self._frame_times: list[float] = []

    def capture(self) -> np.ndarray:
        return self._grab(None)

    def capture_region(self, region: tuple[int, int, int, int]) -> np.ndarray:
        left, top, width, height = region
        return self._grab((int(left), int(top), int(left + width), int(top + height)))

    def get_fps(self) -> float:
        return self._stats.fps

    def get_stats(self) -> CaptureStats:
        return self._stats

    def get_reused_frames(self) -> int:
        return self._reused_frames

    def _grab(self, dxgi_region) -> np.ndarray:
        start = time.perf_counter()
        frame = self._cam.grab(region=dxgi_region)
        if frame is None:
            if self._last_frame is not None:
                self._reused_frames += 1
            else:
                deadline = time.perf_counter() + self._first_frame_timeout
                while frame is None and time.perf_counter() < deadline:
                    frame = self._cam.grab(region=dxgi_region)
                if frame is None:
                    raise RuntimeError("DXGI 在超时前没有产生任何帧")
        if frame is not None:
            self._last_frame = frame[:, :, :3] if frame.shape[2] == 4 else frame
        self._update_stats(start)
        return self._last_frame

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

    def close(self) -> None:
        cam = self._cam
        if cam is not None:
            try:
                type(cam).__del__ = lambda self: None
            except Exception:
                pass
            _DETACHED_CAMERAS.append(cam)
        self._cam = None
        self._last_frame = None

    def __enter__(self) -> "DXGICapture":
        return self

    def __exit__(self, *_):
        self.close()
