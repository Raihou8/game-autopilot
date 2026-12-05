"""低级键盘钩子：带注入事件过滤的按键时间戳采集。

不用 pynput：它的回调不暴露 KBDLLHOOKSTRUCT，拿不到 LLKHF_INJECTED 标志。
没有这个过滤，其他软件（宏、输入法、远程桌面）注入的按键会被人机按键
混在一起，录出来的数据无法修复。

本模块只读取，不发送、不拦截、不改写任何按键。
"""

from __future__ import annotations

import ctypes
import threading
import time
from ctypes import wintypes
from dataclasses import dataclass, field
from typing import Callable, Optional

WH_KEYBOARD_LL = 13
WM_KEYDOWN = 0x0100
WM_KEYUP = 0x0101
WM_SYSKEYDOWN = 0x0104
WM_SYSKEYUP = 0x0105
LLKHF_INJECTED = 0x10

# dwExtraInfo 是指针宽度的无符号整数；用 WPARAM 等价表示
# （Win32 里 ULONG_PTR 与 WPARAM/UINT_PTR 同宽）。
# 之前这里写成了 GetWindowLongPtrW 函数对象，ctypes 在 _fields_ 里会报
# "must be a C type"。
ULONG_PTR = ctypes.c_size_t


class KBDLLHOOKSTRUCT(ctypes.Structure):
    _fields_ = [
        ("vkCode", wintypes.DWORD),
        ("scanCode", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


HOOKPROC = ctypes.WINFUNCTYPE(
    ctypes.c_ssize_t, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM
)


@dataclass
class KeyEvent:
    timestamp: float
    vk: int
    down: bool
    injected: bool
    scan_code: int = 0


@dataclass
class KeyboardRecorder:
    """后台线程里跑消息循环，把按键事件回调出去。

    `on_event` 在钩子线程内被调用，必须足够快：只做 append，不要做 IO。
    """

    on_event: Callable[[KeyEvent], None]
    clock: Callable[[], float] = time.monotonic
    drop_injected: bool = True
    events: list[KeyEvent] = field(default_factory=list)
    _thread: Optional[threading.Thread] = None
    _hook: Optional[int] = None
    _running: bool = False
    _ready = threading.Event()
    _error: Optional[str] = None

    def start(self, timeout: float = 3.0) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout):
            raise RuntimeError("键盘钩子启动超时")
        if self._error:
            raise RuntimeError(f"键盘钩子安装失败：{self._error}")

    def stop(self) -> None:
        self._running = False
        thread = self._thread
        if thread is not None:
            thread.join(timeout=2.0)
        self._thread = None

    def _run(self) -> None:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

        user32.SetWindowsHookExW.restype = wintypes.HHOOK
        user32.SetWindowsHookExW.argtypes = [
            ctypes.c_int,
            HOOKPROC,
            wintypes.HINSTANCE,
            wintypes.DWORD,
        ]
        user32.CallNextHookEx.restype = ctypes.c_ssize_t
        user32.CallNextHookEx.argtypes = [
            wintypes.HHOOK,
            ctypes.c_int,
            wintypes.WPARAM,
            wintypes.LPARAM,
        ]
        user32.UnhookWindowsHookEx.argtypes = [wintypes.HHOOK]
        user32.GetMessageW.argtypes = [
            ctypes.POINTER(wintypes.MSG),
            wintypes.HWND,
            wintypes.UINT,
            wintypes.UINT,
        ]
        user32.GetMessageW.restype = wintypes.BOOL
        # 不声明 restype 时 ctypes 默认按 c_int 截断返回的 64 位句柄，
        # SetWindowsHookExW 就会拿到无效的 hMod 并返回 126（找不到模块）。
        kernel32.GetModuleHandleW.restype = wintypes.HMODULE
        kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]

        def callback(code, wparam, lparam):
            if code >= 0:
                try:
                    info = ctypes.cast(
                        lparam, ctypes.POINTER(KBDLLHOOKSTRUCT)
                    ).contents
                    down = wparam in (WM_KEYDOWN, WM_SYSKEYDOWN)
                    up = wparam in (WM_KEYUP, WM_SYSKEYUP)
                    if down or up:
                        event = KeyEvent(
                            timestamp=self.clock(),
                            vk=int(info.vkCode),
                            down=down,
                            injected=bool(info.flags & LLKHF_INJECTED),
                            scan_code=int(info.scanCode),
                        )
                        if not (self.drop_injected and event.injected):
                            self.events.append(event)
                            self.on_event(event)
                except Exception:
                    pass
            return user32.CallNextHookEx(None, code, wparam, lparam)

        self._proc = HOOKPROC(callback)
        hook = user32.SetWindowsHookExW(
            WH_KEYBOARD_LL, self._proc, kernel32.GetModuleHandleW(None), 0
        )
        if not hook:
            self._error = f"SetWindowsHookExW 返回 0（错误码 {ctypes.get_last_error()}）"
            self._ready.set()
            return
        self._hook = hook
        self._ready.set()

        message = wintypes.MSG()
        while self._running:
            result = user32.GetMessageW(ctypes.byref(message), None, 0, 0)
            if result in (0, -1):
                break
        user32.UnhookWindowsHookEx(hook)
        self._hook = None
