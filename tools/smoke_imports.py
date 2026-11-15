"""无头冒烟测试：导入、插件装配、动作分发。

依赖安装后直接运行，或使用：
  uv run --no-project --with numpy --with opencv-python --with pynput \
    --with pywin32 --with pydantic --with pyyaml python tools/smoke_imports.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from game_autopilot.core.actions import Move, Press, Stop  # noqa: E402
from game_autopilot.core.config import CoreConfig  # noqa: E402
from game_autopilot.core.controls.movement import MovementController  # noqa: E402
from game_autopilot.core.execution import ActionExecutor  # noqa: E402
from game_autopilot.core.ports import GameDeps  # noqa: E402
from game_autopilot.core.session import Services  # noqa: E402
from game_autopilot.core.types import Direction, Rect  # noqa: E402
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
        return Rect(100, 50, 1280, 720)

    def foreground_title(self) -> str:
        return "dummy"


def main() -> int:
    log = logging.getLogger("smoke")
    controller = DummyController()
    movement = MovementController(controller)
    services = Services(window=DummyWindow(), capture=None, detector=None, ocr=None)
    deps = GameDeps(
        core=CoreConfig(),
        config=DnfConfig(),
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
    executor.execute([Move(Direction.RIGHT, 40), Press("continue"), Stop()])
    executor.update()
    assert ("down", "right") in controller.actions, controller.actions
    assert ("press", "f10") in controller.actions, controller.actions
    print("smoke ok:", type(components.policy).__name__, type(components.perception).__name__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
