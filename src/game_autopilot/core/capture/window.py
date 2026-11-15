from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import win32con
import win32gui

from ..types import Rect

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WindowInfo:
    hwnd: int
    title: str
    window_rect: Rect
    client_rect: Rect


class GameWindow:
    def __init__(self, title: str):
        self.title = title
        self.hwnd: Optional[int] = None

    def find(self, title: str | None = None) -> bool:
        if title:
            self.title = title
        if not self.title:
            return False
        hwnd = win32gui.FindWindow(None, self.title)
        if not hwnd:
            hwnd = self._find_partial(self.title)
        self.hwnd = hwnd or None
        if self.hwnd:
            logger.info("已找到窗口：%r（句柄=%s）", win32gui.GetWindowText(self.hwnd), self.hwnd)
            return True
        return False

    def require(self) -> int:
        if not self.hwnd:
            if not self.find():
                raise RuntimeError(f"未找到游戏窗口：{self.title!r}")
        return self.hwnd

    def refresh(self) -> WindowInfo:
        hwnd = self.require()
        left, top, right, bottom = win32gui.GetWindowRect(hwnd)
        client_left, client_top = win32gui.ClientToScreen(hwnd, (0, 0))
        _, _, client_width, client_height = win32gui.GetClientRect(hwnd)
        return WindowInfo(
            hwnd=hwnd,
            title=win32gui.GetWindowText(hwnd),
            window_rect=Rect.from_ltrb(left, top, right, bottom),
            client_rect=Rect(client_left, client_top, client_width, client_height),
        )

    def client_screen_rect(self) -> Rect:
        return self.refresh().client_rect

    def is_foreground(self) -> bool:
        if not self.hwnd:
            return False
        try:
            return win32gui.GetForegroundWindow() == self.hwnd
        except Exception:
            return False

    def is_valid(self) -> bool:
        return bool(self.hwnd and win32gui.IsWindow(self.hwnd))

    def bring_to_front(self) -> bool:
        hwnd = self.require()
        if win32gui.IsIconic(hwnd):
            win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
        if win32gui.GetForegroundWindow() == hwnd:
            return True
        try:
            import ctypes

            user32 = ctypes.windll.user32
            user32.keybd_event(0x12, 0, 0, 0)
            user32.keybd_event(0x12, 0, 0x0002, 0)
            user32.SetForegroundWindow(hwnd)
            win32gui.BringWindowToTop(hwnd)
        except Exception as error:
            logger.debug("SetForegroundWindow 失败：%s", error)
        return win32gui.GetForegroundWindow() == hwnd

    @staticmethod
    def list_all() -> list[tuple[int, str]]:
        windows: list[tuple[int, str]] = []

        def callback(hwnd, _):
            if win32gui.IsWindowVisible(hwnd):
                title = win32gui.GetWindowText(hwnd)
                if title:
                    windows.append((int(hwnd), title))
            return True

        win32gui.EnumWindows(callback, None)
        return windows

    @staticmethod
    def foreground_title() -> str:
        try:
            hwnd = win32gui.GetForegroundWindow()
            return win32gui.GetWindowText(hwnd) if hwnd else ""
        except Exception:
            return ""

    @staticmethod
    def _find_partial(partial: str) -> int:
        found = 0
        needle = partial.lower()

        def callback(hwnd, _):
            nonlocal found
            if win32gui.IsWindowVisible(hwnd):
                title = win32gui.GetWindowText(hwnd)
                if needle in title.lower():
                    found = hwnd
                    return False
            return True

        win32gui.EnumWindows(callback, None)
        return found
