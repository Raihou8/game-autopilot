"""阶段 3/4 的无头测试：轮换、城镇恢复、换角色、进图。"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from game_autopilot.core.observation import Observation  # noqa: E402
from game_autopilot.core.session import Services, StepContext, Timers, WorkflowStatus  # noqa: E402
from game_autopilot.core.types import Frame  # noqa: E402
from game_autopilot.core.vision.ocr import TextItem  # noqa: E402
from game_autopilot.games.dnf.character_history import DailyCharacterLog  # noqa: E402
from game_autopilot.games.dnf.config import (  # noqa: E402
    BagCleanerSettings,
    CharacterSettings,
    CharactersSettings,
    DnfConfig,
    MysteryShopSettings,
)
from game_autopilot.games.dnf.flows.bag_cleaner import BagCleaner  # noqa: E402
from game_autopilot.games.dnf.flows.character_switch import (  # noqa: E402
    CharacterSwitcher,
    CharacterSwitchWorkflow,
)
from game_autopilot.games.dnf.flows.continue_prompt import ContinuePromptWorkflow  # noqa: E402
from game_autopilot.games.dnf.flows.dungeon_entry import DungeonEntryWorkflow  # noqa: E402
from game_autopilot.games.dnf.flows.mystery_shop import MysteryShop  # noqa: E402
from game_autopilot.games.dnf.flows.town_recovery import TownRecoveryWorkflow  # noqa: E402
from game_autopilot.games.dnf.rotation import CharacterRotation  # noqa: E402
from game_autopilot.games.dnf.session import DnfSession  # noqa: E402


class FakeIO:
    def __init__(self):
        self.clicks: list[tuple[int, int]] = []
        self.presses: list[str] = []
        self.holds: list[str] = []

    def click(self, point, double: bool = False):
        self.clicks.append(point)

    def press(self, key: str) -> bool:
        self.presses.append(key)
        return True

    def hold(self, direction):
        self.holds.append(getattr(direction, "value", str(direction)))

    def approach(self, direction, pixels):
        pass

    def stop(self):
        pass

    def release_all(self):
        pass

    def is_foreground(self) -> bool:
        return True


class FakeOcr:
    def __init__(self, items):
        self.items = list(items)

    def is_available(self) -> bool:
        return True

    def read(self, image):
        return list(self.items)


def make_ctx(now, io, ocr, obs=None):
    obs = obs or Observation(screen=(1280, 720), player=None)
    return StepContext(
        frame=Frame(image=np.zeros((720, 1280, 3), dtype=np.uint8), index=0, captured_at=now[0]),
        obs=obs,
        state="playing",
        services=Services(window=None, capture=None, detector=None, ocr=ocr),
        io=io,
        timers=Timers(clock=lambda: now[0]),
        log=logging.getLogger("phase34"),
    )


def card_items():
    return [
        TextItem("游戏开始", 0.9, (10, 10, 120, 40), (65, 25)),
        TextItem("1,500,000", 0.9, (450, 250, 550, 270), (500, 260)),
        TextItem("115级 测试角色", 0.9, (440, 220, 560, 240), (500, 230)),
        TextItem("156+32", 0.9, (480, 290, 520, 310), (500, 300)),
    ]


def main() -> int:
    log = logging.getLogger("phase34")

    roles = [
        CharacterSettings(id="A", name="甲", runs=2),
        CharacterSettings(id="B", name="乙", runs=2),
    ]
    rotation = CharacterRotation(roles, log=log)
    session = DnfSession(max_runs=2, rotation=rotation)
    session.note_run_start()
    session.note_run_start()
    assert session.should_rotate()
    next_role = rotation.activate("乙")
    session.apply_role(next_role)
    assert next_role.id == "B" and session.runs == 0 and session.run_limit == 2

    # 城镇恢复请求进图；选角页面请求换角色。
    now = [100.0]
    io = FakeIO()
    ocr = FakeOcr([TextItem("频道", 0.9, (10, 10, 50, 30), (30, 20))])
    ctx = make_ctx(now, io, ocr)
    session = DnfSession(max_runs=10)
    recovery = TownRecoveryWorkflow(DnfConfig(), session, None, log)
    assert recovery.is_active(ctx)
    assert recovery.step(ctx) == WorkflowStatus.DONE
    assert session.entry_required

    session.entry_required = False
    ocr.items = [TextItem("游戏开始", 0.9, (10, 10, 120, 40), (65, 25))]
    assert recovery.step(ctx) == WorkflowStatus.DONE
    assert session.switch_requested

    # 启动时已经在副本里：进图流程不能按 ESC。
    now = [200.0]
    io = FakeIO()
    ocr = FakeOcr([TextItem("再次挑战", 0.9, (900, 20, 1100, 60), (1000, 40))])
    ctx = make_ctx(now, io, ocr)
    session = DnfSession(max_runs=10)
    session.entry_required = True
    entry = DungeonEntryWorkflow(DnfConfig(), session, log)
    assert entry.is_active(ctx)
    assert entry.step(ctx) == WorkflowStatus.DONE
    assert not session.entry_required
    assert not io.presses, io.presses

    # 直接从选角页面换角色。
    history_path = ROOT / "logs" / "smoke_character_runs.json"
    history_path.unlink(missing_ok=True)
    history = DailyCharacterLog(path=str(history_path), log=log)
    switcher = CharacterSwitcher(DnfConfig(characters=CharactersSettings(roles=roles)), history, log)
    shop = MysteryShop(MysteryShopSettings(enabled=False), log)
    rotation = CharacterRotation(roles, log=log)
    session = DnfSession(max_runs=2, rotation=rotation)
    session.request_switch("刷满次数")
    workflow = CharacterSwitchWorkflow(
        DnfConfig(characters=CharactersSettings(roles=roles)),
        session,
        switcher,
        shop,
        rotation,
        history,
        log,
    )
    now = [300.0]
    io = FakeIO()
    ocr = FakeOcr(card_items())
    ctx = make_ctx(now, io, ocr)
    assert workflow.is_active(ctx)
    # 准备
    assert workflow.step(ctx) == WorkflowStatus.RUNNING  # 准备
    now[0] += 1.0
    assert workflow.step(ctx) == WorkflowStatus.RUNNING  # 返回城镇 -> 选角页面
    now[0] += 1.0
    assert workflow.step(ctx) == WorkflowStatus.RUNNING  # 扫描
    assert workflow.step(ctx) == WorkflowStatus.RUNNING  # 点击激活
    assert io.clicks == [(500, 260)], io.clicks
    now[0] += 2.0
    ocr.items = [TextItem("频道", 0.9, (10, 10, 50, 30), (30, 20))]
    assert workflow.step(ctx) == WorkflowStatus.DONE
    assert not session.switch_requested
    assert session.entry_required
    assert session.runs == 0
    assert history.is_farmed(None, "测试角色")
    assert rotation.current.id == "B", rotation.current.id

    # 只有配置一个角色时，疲劳为 0 也必须进入换角色流程，而不是直接停止。
    single_roles = [CharacterSettings(id="Only", name="唯一角色", runs=2)]
    single_rotation = CharacterRotation(single_roles, log=log)
    single_session = DnfSession(max_runs=2, rotation=single_rotation)
    assert single_session.can_switch

    class ZeroFatigue:
        def read(self, dets, screen, image=None, ocr=None):
            return 0

    prompt_obs = Observation(screen=(1280, 720), ui=frozenset({"continue_prompt"}))
    now = [400.0]
    io = FakeIO()
    ocr = FakeOcr([TextItem("是否继续", 0.9, (500, 100, 700, 130), (600, 115))])
    ctx = make_ctx(now, io, ocr, obs=prompt_obs)
    prompt = ContinuePromptWorkflow(
        DnfConfig(characters=CharactersSettings(roles=single_roles)),
        single_session,
        log,
        BagCleaner(BagCleanerSettings(enabled=False), log),
        MysteryShop(MysteryShopSettings(enabled=False), log),
        ZeroFatigue(),
    )
    status = WorkflowStatus.RUNNING
    for _ in range(10):
        status = prompt.step(ctx)
        if status != WorkflowStatus.RUNNING:
            break
        now[0] += 1.0
    assert single_session.switch_requested, single_session.switch_reason
    assert single_session.switch_reason == "疲劳耗尽", single_session.switch_reason

    history_path.unlink(missing_ok=True)
    print("phase 3/4 smoke ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
