from __future__ import annotations

import ctypes
import logging
import math
import random
import time
from typing import Callable, Optional

from pynput.keyboard import Controller as KeyboardController, Key
from pynput.mouse import Button, Controller as MouseController

from .base import InputConfig

logger = logging.getLogger(__name__)

_DIRECTINPUT_KEYS = {
    "enter": "enter",
    "space": "space",
    "tab": "tab",
    "escape": "esc",
    "esc": "esc",
    "shift": "shift",
    "ctrl": "ctrl",
    "right_ctrl": "ctrlright",
    "alt": "alt",
    "backspace": "backspace",
    "delete": "delete",
    "up": "up",
    "down": "down",
    "left": "left",
    "right": "right",
    "home": "home",
    "end": "end",
    "page_up": "pageup",
    "page_down": "pagedown",
    "f1": "f1",
    "f2": "f2",
    "f3": "f3",
    "f4": "f4",
    "f5": "f5",
    "f6": "f6",
    "f7": "f7",
    "f8": "f8",
    "f9": "f9",
    "f10": "f10",
    "f11": "f11",
    "f12": "f12",
}

_PYNPUT_KEYS = {
    "enter": Key.enter,
    "space": Key.space,
    "tab": Key.tab,
    "escape": Key.esc,
    "esc": Key.esc,
    "shift": Key.shift,
    "ctrl": Key.ctrl,
    "right_ctrl": Key.ctrl_r,
    "alt": Key.alt,
    "backspace": Key.backspace,
    "delete": Key.delete,
    "up": Key.up,
    "down": Key.down,
    "left": Key.left,
    "right": Key.right,
    "home": Key.home,
    "end": Key.end,
    "page_up": Key.page_up,
    "page_down": Key.page_down,
    "f1": Key.f1,
    "f2": Key.f2,
    "f3": Key.f3,
    "f4": Key.f4,
    "f5": Key.f5,
    "f6": Key.f6,
    "f7": Key.f7,
    "f8": Key.f8,
    "f9": Key.f9,
    "f10": Key.f10,
    "f11": Key.f11,
    "f12": Key.f12,
}


class DirectInputKeyboard:
    """使用扫描码发送按键，DirectInput 游戏（DNF）才会响应。"""

    _RIGHT_CTRL_SCANCODE = 0x1D

    def __init__(self):
        import pydirectinput

        pydirectinput.FAILSAFE = False
        self._pydirectinput = pydirectinput

    def press(self, key: str) -> None:
        if key == "right_ctrl":
            self._send_extended_scan(self._RIGHT_CTRL_SCANCODE, key_up=False)
            return
        self._pydirectinput.keyDown(_DIRECTINPUT_KEYS.get(key, key))

    def release(self, key: str) -> None:
        if key == "right_ctrl":
            self._send_extended_scan(self._RIGHT_CTRL_SCANCODE, key_up=True)
            return
        self._pydirectinput.keyUp(_DIRECTINPUT_KEYS.get(key, key))

    def _send_extended_scan(self, scan_code: int, key_up: bool) -> None:
        p = self._pydirectinput
        flags = p.KEYEVENTF_SCANCODE | p.KEYEVENTF_EXTENDEDKEY
        if key_up:
            flags |= p.KEYEVENTF_KEYUP
        extra = ctypes.c_ulong(0)
        key_input = p.Input_I()
        key_input.ki = p.KeyBdInput(0, scan_code, flags, 0, ctypes.pointer(extra))
        event = p.Input(ctypes.c_ulong(1), key_input)
        p.SendInput(1, ctypes.pointer(event), ctypes.sizeof(event))


class PynputKeyboard:
    def __init__(self):
        self._controller = KeyboardController()

    def press(self, key: str) -> None:
        self._controller.press(_PYNPUT_KEYS.get(key, key))

    def release(self, key: str) -> None:
        self._controller.release(_PYNPUT_KEYS.get(key, key))


def create_keyboard_backend():
    try:
        return DirectInputKeyboard()
    except Exception as error:
        logger.warning("pydirectinput 不可用，回退到 pynput（部分游戏可能不响应）：%s", error)
        return PynputKeyboard()


class InputController:
    """键鼠门面：带前台守卫和暂停闸门。"""

    enabled = True
    guard: Optional[Callable[[], bool]] = None

    def __init__(self, config: Optional[InputConfig] = None):
        self.config = config or InputConfig()
        self.keyboard = create_keyboard_backend()
        self.mouse = MouseController()
        self._pressed_keys: set[str] = set()
        self._pressed_buttons: set[Button] = set()

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)

    def _allowed(self) -> bool:
        if not self.enabled:
            return False
        if self.guard is None:
            return True
        try:
            return bool(self.guard())
        except Exception:
            return False

    def _delay(self) -> None:
        if not self.config.humanize:
            time.sleep(0.01)
            return
        low, high = self.config.random_delay_range
        time.sleep(random.uniform(low, high))

    @staticmethod
    def normalize_key(key: str) -> str:
        key = key.strip().lower()
        if key in _DIRECTINPUT_KEYS:
            return key
        if len(key) == 1:
            return key
        raise ValueError(f"未知按键：{key}")

    def key_press(self, key: str, duration: float = 0.1) -> None:
        if not self._allowed():
            return
        normalized = self.normalize_key(key)
        self.keyboard.press(normalized)
        self._pressed_keys.add(normalized)
        try:
            time.sleep(duration)
        finally:
            self.keyboard.release(normalized)
            self._pressed_keys.discard(normalized)
        self._delay()

    def key_down(self, key: str) -> None:
        if not self._allowed():
            return
        normalized = self.normalize_key(key)
        self.keyboard.press(normalized)
        self._pressed_keys.add(normalized)

    def key_up(self, key: str) -> None:
        normalized = self.normalize_key(key)
        self.keyboard.release(normalized)
        self._pressed_keys.discard(normalized)

    def key_sequence(self, keys: list[str], interval: float = 0.15) -> None:
        for index, key in enumerate(keys):
            if index:
                time.sleep(interval)
            self.key_press(key)

    def get_mouse_position(self) -> tuple[int, int]:
        return self.mouse.position

    def mouse_move(self, x: int, y: int, smooth: Optional[bool] = None) -> None:
        if not self._allowed():
            return
        use_smooth = self.config.smooth_mouse if smooth is None else smooth
        if use_smooth and self.config.humanize:
            self._smooth_move(x, y)
        else:
            self.mouse.position = (x, y)

    def _smooth_move(self, target_x: int, target_y: int) -> None:
        start_x, start_y = self.mouse.position
        distance = math.hypot(target_x - start_x, target_y - start_y)
        if distance < 10:
            self.mouse.position = (target_x, target_y)
            return
        ctrl_x = (start_x + target_x) / 2 + random.randint(-50, 50)
        ctrl_y = (start_y + target_y) / 2 + random.randint(-50, 50)
        duration = min(self.config.mouse_speed * (distance / 500), 0.3)
        steps = max(int(duration * 60), 1)
        for index in range(steps + 1):
            t = index / steps
            x = (1 - t) ** 2 * start_x + 2 * (1 - t) * t * ctrl_x + t**2 * target_x
            y = (1 - t) ** 2 * start_y + 2 * (1 - t) * t * ctrl_y + t**2 * target_y
            self.mouse.position = (int(x), int(y))
            time.sleep(duration / steps)

    def click(self, x: int, y: int, double: bool = False, button: str = "left") -> None:
        if not self._allowed():
            return
        self.mouse_move(x, y)
        mapping = {"left": Button.left, "right": Button.right, "middle": Button.middle}
        btn = mapping.get(button.lower(), Button.left)
        count = 2 if double else 1
        for _ in range(count):
            self.mouse.press(btn)
            self._pressed_buttons.add(btn)
            try:
                time.sleep(0.05)
            finally:
                self.mouse.release(btn)
                self._pressed_buttons.discard(btn)
            if count > 1:
                time.sleep(0.1)
        self._delay()

    def release_all_inputs(self) -> None:
        for key in tuple(self._pressed_keys):
            try:
                self.keyboard.release(key)
            except Exception as error:
                logger.warning("释放按键 %r 失败：%s", key, error)
            else:
                self._pressed_keys.discard(key)
        for button in tuple(self._pressed_buttons):
            try:
                self.mouse.release(button)
            except Exception as error:
                logger.warning("释放鼠标按键 %r 失败：%s", button, error)
            else:
                self._pressed_buttons.discard(button)
