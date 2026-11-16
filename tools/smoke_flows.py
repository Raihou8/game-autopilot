"""阶段 2 流程的无头测试：疲劳、模板、翻牌、商店空闲。"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from game_autopilot.core.observation import Entity, EntityRole, Observation  # noqa: E402
from game_autopilot.core.session import Services, StepContext, Timers, WorkflowStatus  # noqa: E402
from game_autopilot.core.types import Frame  # noqa: E402
from game_autopilot.core.vision.ocr import TextItem  # noqa: E402
from game_autopilot.core.vision.templates import read_image  # noqa: E402
from game_autopilot.games.dnf.config import (  # noqa: E402
    BagCleanerSettings,
    CardFlipSettings,
    FatigueSettings,
    MysteryShopSettings,
)
from game_autopilot.games.dnf.flows.bag_cleaner import BagCleaner  # noqa: E402
from game_autopilot.games.dnf.flows.card_flip import CardFlipWorkflow  # noqa: E402
from game_autopilot.games.dnf.flows.fatigue import FatigueReader  # noqa: E402
from game_autopilot.games.dnf.flows.mystery_shop import MysteryShop  # noqa: E402


class FakeIO:
    def __init__(self):
        self.clicks: list[tuple[int, int]] = []
        self.presses: list[str] = []
        self.stops = 0

    def click(self, point, double: bool = False):
        self.clicks.append(point)

    def press(self, key: str) -> bool:
        self.presses.append(key)
        return True

    def stop(self):
        self.stops += 1

    def release_all(self):
        pass


class FakeOcr:
    def __init__(self, items):
        self.items = items

    def is_available(self) -> bool:
        return True

    def read(self, image):
        return list(self.items)


def make_ctx(image, obs, now, io, ocr=None):
    return StepContext(
        frame=Frame(image=image, index=0, captured_at=now[0]),
        obs=obs,
        state="menu",
        services=Services(window=None, capture=None, detector=None, ocr=ocr),
        io=io,
        timers=Timers(clock=lambda: now[0]),
        log=logging.getLogger("flows-smoke"),
    )


def canvas_with(template, x: int, y: int, size=(400, 300)) -> np.ndarray:
    canvas = np.full((size[1], size[0], 3), 30, dtype=np.uint8)
    h, w = template.shape[:2]
    canvas[y : y + h, x : x + w] = template
    return canvas


def main() -> int:
    log = logging.getLogger("flows-smoke")

    # 疲劳解析复用提示确认的同一次 OCR
    reader = FatigueReader(FatigueSettings(), log)
    dets = [
        TextItem("80/188", 0.9, (1020, 675, 1120, 695), (1070, 685)),
        TextItem("是否继续", 0.9, (500, 200, 700, 230), (600, 215)),
    ]
    assert reader.read(dets, (1280, 720)) == 80
    # 全屏 OCR 把斜杠读成 7 时，用文本框紧裁切 + 二值化放大重认。
    class ZoomOcr:
        def __init__(self):
            self.calls = 0

        def is_available(self):
            return True

        def read(self, image):
            self.calls += 1
            return [TextItem("172/188", 0.99, (0, 0, 10, 10), (5, 5))]

    zoom_ocr = ZoomOcr()
    canvas = np.zeros((600, 1067, 3), dtype=np.uint8)
    garbled = [TextItem("1727188", 0.94, (854, 576, 895, 587), (874, 581))]
    assert reader.read(garbled, (1067, 600)) is None
    assert reader.read(garbled, (1067, 600), canvas, zoom_ocr) == 172
    assert zoom_ocr.calls >= 1
    assert reader.read([TextItem("疲劳不足", 0.9, (0, 0, 10, 10), (5, 5))], (1280, 720)) == 0

    # 背包图标模板匹配
    bag_template_path = ROOT / "data" / "ui_templates" / "bag_full_icon.png"
    bag_template = read_image(str(bag_template_path))
    assert bag_template is not None, "bag template missing"
    bag_canvas = canvas_with(bag_template, 40, 50)
    bag = BagCleaner(
        BagCleanerSettings(icon_templates=[str(bag_template_path)], match_threshold=0.9), log
    )
    icon = bag._find_icon(bag_canvas)
    assert icon == (40 + bag_template.shape[1] // 2, 50 + bag_template.shape[0] // 2), icon

    # 商店物品匹配与「没有商店」快速返回
    shop_template_path = ROOT / "data" / "shop_templates" / "item_bag3.png"
    shop_template = read_image(str(shop_template_path))
    assert shop_template is not None, "shop template missing"
    shop_canvas = canvas_with(shop_template, 120, 90)
    shop = MysteryShop(
        MysteryShopSettings(templates=[str(shop_template_path)], match_threshold=0.95), log
    )
    centers = shop.find_items(shop_canvas)
    assert centers, centers
    assert abs(centers[0][0] - (120 + shop_template.shape[1] // 2)) <= 2, centers

    now = [100.0]
    io = FakeIO()
    obs = Observation(screen=(400, 300), ui=frozenset())
    ctx = make_ctx(shop_canvas, obs, now, io, ocr=FakeOcr([TextItem("频道", 0.9, (0, 0, 9, 9), (3, 3))]))
    assert shop.run(ctx) == WorkflowStatus.DONE
    assert not io.clicks

    # 翻牌：优先紫卡，等待结束后完成
    card = Entity(
        label="purple_card",
        role=EntityRole.PICKUP,
        confidence=0.9,
        bbox=(280, 150, 360, 210),
        center=(320, 180),
        size=(80, 60),
    )
    card_obs = Observation(
        screen=(640, 360),
        player=None,
        entities={EntityRole.PICKUP: (card,)},
        ui=frozenset({"card_flip"}),
    )
    now = [200.0]
    io = FakeIO()
    ctx = make_ctx(np.zeros((360, 640, 3), dtype=np.uint8), card_obs, now, io)
    workflow = CardFlipWorkflow(CardFlipSettings(), log)
    assert workflow.is_active(ctx)
    assert workflow.step(ctx) == WorkflowStatus.RUNNING
    assert io.clicks == [(320, 180)], io.clicks
    now[0] += 2.0
    assert workflow.step(ctx) == WorkflowStatus.DONE

    # 提示顺序：背包 → 商店 → 疲劳 → 拾取 → 继续
    from game_autopilot.games.dnf.config import DnfConfig  # noqa: E402
    from game_autopilot.games.dnf.flows.continue_prompt import ContinuePromptWorkflow  # noqa: E402
    from game_autopilot.games.dnf.session import DnfSession  # noqa: E402

    calls: list[str] = []

    class FakeStep:
        def __init__(self, name):
            self.name = name

        def run(self, ctx):
            calls.append(self.name)
            return WorkflowStatus.DONE

        def reset(self):
            pass

    class FakeFatigue:
        def read(self, dets, screen, image=None, ocr=None):
            calls.append("fatigue")
            return 50

    prompt_obs = Observation(screen=(640, 360), ui=frozenset({"continue_prompt"}))
    now = [300.0]
    io = FakeIO()
    ocr = FakeOcr([TextItem("是否继续", 0.9, (500, 100, 700, 130), (600, 115))])
    ctx = make_ctx(np.zeros((360, 640, 3), dtype=np.uint8), prompt_obs, now, io, ocr=ocr)
    workflow = ContinuePromptWorkflow(
        DnfConfig(),
        DnfSession(max_runs=10),
        log,
        FakeStep("bag"),
        FakeStep("shop"),
        FakeFatigue(),
    )
    status = WorkflowStatus.RUNNING
    for _ in range(20):
        status = workflow.step(ctx)
        if status != WorkflowStatus.RUNNING:
            break
        now[0] += 1.0
    assert calls == ["bag", "shop", "fatigue"], calls
    assert io.stops >= 1, "进入提示时没有释放方向键"
    assert io.presses[0] == "pickup", io.presses
    assert "continue" in io.presses, io.presses
    assert ContinuePromptWorkflow._matches_prompt("是否 继续？")

    # 提示框刚出现时 OCR 可能晚一帧：第一次未命中必须重试，不能直接判失败。
    class SequenceOcr:
        def __init__(self, responses):
            self.responses = responses
            self.index = 0

        def is_available(self):
            return True

        def read(self, image):
            index = min(self.index, len(self.responses) - 1)
            self.index += 1
            return self.responses[index]

    seq_ocr = SequenceOcr(
        [[], [TextItem("是否继续", 0.9, (500, 100, 700, 130), (600, 115))]]
    )
    retry_now = [350.0]
    retry_ctx = make_ctx(
        np.zeros((360, 640, 3), dtype=np.uint8),
        prompt_obs,
        retry_now,
        FakeIO(),
        ocr=seq_ocr,
    )
    retry_prompt = ContinuePromptWorkflow(
        DnfConfig(),
        DnfSession(max_runs=10),
        log,
        FakeStep("bag"),
        FakeStep("shop"),
        FakeFatigue(),
    )
    assert retry_prompt.step(retry_ctx) == WorkflowStatus.RUNNING
    assert retry_prompt._armed, "OCR 首帧未命中不应解除武装"
    retry_now[0] += 0.2
    assert retry_prompt.step(retry_ctx) == WorkflowStatus.RUNNING
    assert retry_prompt._phase == "bag"

    # 商店打开后模型暂时检不到 menu：必须先把商店处理完并关闭，不能直接 reset。
    class LostPromptShop:
        def __init__(self):
            self.active = True
            self.closed = False

        def run(self, ctx):
            self.active = False
            self.closed = True
            return WorkflowStatus.DONE

        def reset(self):
            self.active = False

    class IdleHelper:
        active = False

        def run(self, ctx):
            return WorkflowStatus.DONE

        def reset(self):
            pass

    shop_helper = LostPromptShop()
    prompt = ContinuePromptWorkflow(
        DnfConfig(),
        DnfSession(max_runs=10),
        log,
        IdleHelper(),
        shop_helper,
        FakeFatigue(),
    )
    prompt._phase = "shop"
    prompt._armed = True
    prompt._confirmed = True
    no_prompt = Observation(screen=(640, 360), ui=frozenset())
    now = [500.0]
    io = FakeIO()
    ctx = make_ctx(np.zeros((360, 640, 3), dtype=np.uint8), no_prompt, now, io)
    assert prompt.is_active(ctx), "商店处理中不能因为提示消失而丢弃流程"
    status = WorkflowStatus.RUNNING
    for _ in range(6):
        status = prompt.step(ctx)
        if status != WorkflowStatus.RUNNING:
            break
        now[0] += 1.0
    assert shop_helper.closed
    assert status == WorkflowStatus.DONE, status
    assert not io.presses, io.presses

    print("flows smoke ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
