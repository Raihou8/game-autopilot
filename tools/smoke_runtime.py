"""使用假捕获/假检测器的无头运行时测试。

  uv run --no-project --with numpy --with opencv-python --with pynput \
    --with pywin32 --with pydantic --with pyyaml python tools/smoke_runtime.py
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from game_autopilot.core.config import CoreConfig  # noqa: E402
from game_autopilot.core.controls.movement import MovementController  # noqa: E402
from game_autopilot.core.execution import ActionExecutor  # noqa: E402
from game_autopilot.core.ports import GameDeps  # noqa: E402
from game_autopilot.core.runtime import GameRuntime  # noqa: E402
from game_autopilot.core.session import Services  # noqa: E402
from game_autopilot.core.telemetry import Telemetry  # noqa: E402
from game_autopilot.core.types import Rect  # noqa: E402
from game_autopilot.core.vision.base import DetectionResult, RawDetection  # noqa: E402
from game_autopilot.games.dnf.config import DnfConfig  # noqa: E402
from game_autopilot.games.dnf.plugin import DnfPlugin  # noqa: E402


class DummyController:
    def __init__(self):
        self.actions: list[tuple[str, str]] = []

    def key_press(self, key: str, duration: float = 0.1) -> None:
        self.actions.append(("press", key))

    def key_down(self, key: str) -> None:
        self.actions.append(("down", key))

    def key_up(self, key: str) -> None:
        self.actions.append(("up", key))

    def release_all_inputs(self) -> None:
        self.actions.append(("release", "*"))

    def click(self, x: int, y: int, double: bool = False) -> None:
        self.actions.append(("click", f"{x},{y},{double}"))

    def mouse_move(self, x: int, y: int) -> None:
        self.actions.append(("move", f"{x},{y}"))


class DummyWindow:
    def is_foreground(self) -> bool:
        return True

    def client_screen_rect(self) -> Rect:
        return Rect(0, 0, 640, 360)

    def foreground_title(self) -> str:
        return "dummy"


class FakeCapture:
    def capture_region(self, region):
        _, _, width, height = region
        return np.zeros((height, width, 3), dtype=np.uint8)

    def close(self):
        pass

    def get_fps(self):
        return 30.0


class FakeDetector:
    def __init__(self, detections):
        self._detections = detections

    def detect_all(self, image):
        return {"main": DetectionResult(detections=list(self._detections))}

    def close(self):
        pass


def det(label, x, y, w=40, h=60):
    return RawDetection(
        class_id=0,
        class_name=label,
        confidence=0.9,
        bbox=(x - w // 2, y - h // 2, x + w // 2, y + h // 2),
    )


def make_runtime(detector, controller):
    log = logging.getLogger("runtime-smoke")
    config = DnfConfig()
    core = CoreConfig()
    movement = MovementController(controller)
    services = Services(window=DummyWindow(), capture=FakeCapture(), detector=detector, ocr=None)
    deps = GameDeps(
        core=core,
        config=config,
        services=services,
        controller=controller,
        movement=movement,
        log=log,
    )
    components = DnfPlugin().create(deps)
    executor = ActionExecutor(
        controller=controller,
        movement=movement,
        combat=components.combat,
        ability_queue=components.combat.queue,
        keymap=components.keymap,
        window=DummyWindow(),
        logger=log,
    )
    runtime = GameRuntime(
        core=core,
        components=components,
        services=services,
        executor=executor,
        recovery=None,
        telemetry=Telemetry("logs/smoke.jsonl", False),
        log=log,
    )
    return runtime, controller


def main() -> int:
    # 1) 玩家 + 怪物：主循环应产生移动/攻击动作
    runtime, controller = make_runtime(
        FakeDetector([det("hero", 300, 180), det("monster", 340, 180)]), DummyController()
    )
    for _ in range(8):
        runtime.step()
        time.sleep(0.05)
    assert controller.actions, "no input actions were produced"
    assert ("press", "x") in controller.actions, controller.actions
    assert runtime.components.state_machine.state.value in {"playing", "combat"}
    print("combat scenario ok:", runtime.components.state_machine.state.value, controller.actions[:4])

    # 2) 有菜单提示但没有 OCR：绝不能盲按 F10
    runtime, controller = make_runtime(FakeDetector([det("menu", 500, 40)]), DummyController())
    for _ in range(5):
        runtime.step()
    assert ("press", "f10") not in controller.actions, controller.actions
    print("prompt-without-ocr scenario ok:", controller.actions)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
