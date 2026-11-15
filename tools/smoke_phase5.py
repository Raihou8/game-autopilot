"""阶段 5 的无头测试：房间推进、门选择、白图两套导航策略装配。"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from game_autopilot.core.config import CoreConfig  # noqa: E402
from game_autopilot.core.controls.movement import MovementController  # noqa: E402
from game_autopilot.core.observation import Observation  # noqa: E402
from game_autopilot.core.ports import GameDeps  # noqa: E402
from game_autopilot.core.session import Services, StepContext, Timers  # noqa: E402
from game_autopilot.core.types import Frame  # noqa: E402
from game_autopilot.games.dnf.config import (  # noqa: E402
    DnfConfig,
    DungeonMode,
    DungeonSettings,
    WhiteMapSettings,
)
from game_autopilot.games.dnf.nav.doors import Door, choose_door  # noqa: E402
from game_autopilot.games.dnf.nav.minimap import MinimapParser  # noqa: E402
from game_autopilot.games.dnf.nav.path_planner import RightwardPlanner  # noqa: E402
from game_autopilot.games.dnf.plugin import DnfPlugin  # noqa: E402
from game_autopilot.games.dnf.policies.white_map_doors import (  # noqa: E402
    WhiteMapDoorPolicy,
)
from game_autopilot.games.dnf.policies.room_progress import (  # noqa: E402
    RoomProgress,
    RoomState,
)
from game_autopilot.games.dnf.policies.white_map import WhiteMapPolicy  # noqa: E402
from game_autopilot.games.dnf.session import DnfSession  # noqa: E402


class DummyController:
    def key_press(self, key: str, duration: float = 0.1) -> None:
        pass

    def key_down(self, key: str) -> None:
        pass

    def key_up(self, key: str) -> None:
        pass

    def release_all_inputs(self) -> None:
        pass

    def click(self, x: int, y: int, double: bool = False) -> None:
        pass

    def mouse_move(self, x: int, y: int) -> None:
        pass


class FakeIO:
    def click(self, point, double: bool = False):
        pass

    def press(self, key: str) -> bool:
        return True

    def hold(self, direction):
        pass

    def approach(self, direction, pixels):
        pass

    def stop(self):
        pass

    def release_all(self):
        pass

    def is_foreground(self) -> bool:
        return True


def make_ctx(now, image, state="playing"):
    return StepContext(
        frame=Frame(image=image, index=0, captured_at=now[0]),
        obs=Observation(screen=(image.shape[1], image.shape[0])),
        state=state,
        services=Services(window=None, capture=None, detector=None, ocr=None),
        io=FakeIO(),
        timers=Timers(clock=lambda: now[0]),
        log=logging.getLogger("phase5"),
    )


def main() -> int:
    log = logging.getLogger("phase5")

    # 门选择：期望向右/向左时选最靠边的宽圆环。
    doors = [
        Door(100, 300, kind="ring", ring_width=40),
        Door(900, 300, kind="ring", ring_width=40),
    ]
    assert choose_door(doors, "right", (500, 300)).x == 900
    assert choose_door(doors, "left", (500, 300)).x == 100

    # 小地图方向工具。
    assert MinimapParser._direction((1, 40), (73, 40)) == "right"
    assert MinimapParser._direction((1, 40), (1, 76)) == "down"

    # 房间推进：连续空帧进入推进，画面大幅变化判定换房间。
    empty = Observation(screen=(1064, 600))
    blank = np.zeros((600, 1064, 3), dtype=np.uint8)
    room = RoomProgress(
        room_clear_frames=3, planner=RightwardPlanner(), room_change_motion=5.0
    )
    for _ in range(3):
        room.observe(empty, blank)
    assert room.state is RoomState.ADVANCING, room.state
    noise = np.random.randint(0, 255, (600, 1064, 3), dtype=np.uint8)
    room.observe(empty, noise)
    assert room.room_index == 1, room.room_index
    assert room.advance_direction(empty, blank) == "right"

    # 白图策略：空场景应向右推进。
    now = [100.0]
    ctx = make_ctx(now, blank)
    session = DnfSession(max_runs=10)
    white = WhiteMapPolicy(
        DnfConfig(dungeon=DungeonSettings(mode=DungeonMode.WHITE_MAP)),
        None,
        session,
        log,
    )
    actions = white.tick(ctx)
    assert actions, actions

    # 白图-门导航策略：没有小地图/门时先停一下，超时后回退向右。
    door_session = DnfSession(max_runs=10)
    door_policy = WhiteMapDoorPolicy(
        DnfConfig(
            dungeon=DungeonSettings(mode=DungeonMode.WHITE_MAP),
            white_map=WhiteMapSettings(navigation="doors"),
        ),
        None,
        door_session,
        log,
    )
    now = [200.0]
    ctx = make_ctx(now, blank)
    door_policy.tick(ctx)
    now[0] += 2.0
    actions = door_policy.tick(ctx)
    assert actions, actions

    # 插件按两个模式 / 白图两套导航创建策略。
    for mode, navigation, expected in (
        (DungeonMode.ABYSS, "rooms", "AbyssPolicy"),
        (DungeonMode.WHITE_MAP, "rooms", "WhiteMapPolicy"),
        (DungeonMode.WHITE_MAP, "doors", "WhiteMapDoorPolicy"),
    ):
        config = DnfConfig(
            dungeon=DungeonSettings(mode=mode),
            white_map=WhiteMapSettings(navigation=navigation),
        )
        movement = MovementController(DummyController())
        deps = GameDeps(
            core=CoreConfig(),
            config=config,
            services=Services(window=None, capture=None, detector=None, ocr=None),
            controller=DummyController(),
            movement=movement,
            log=log,
        )
        components = DnfPlugin().create(deps)
        assert type(components.policy).__name__ == expected, type(components.policy).__name__

    print("phase 5 smoke ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
