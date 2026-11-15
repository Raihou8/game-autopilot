from __future__ import annotations

import logging

from ....core.observation import EntityRole
from ....core.session import StepContext, WorkflowPolicy, WorkflowStatus
from ....core.types import Point
from ..config import CardFlipSettings
from ..perception import UiFlag


class CardFlipWorkflow:
    """选择结算翻牌；检测到紫卡时优先。

    以独立工作流实现，而不是进入 CARD_FLIP 状态，避免模型把 `brand` 误检后
    把状态机锁死。
    """

    id = "card_flip"
    display_name = "翻牌"
    policy = WorkflowPolicy(priority=45, timeout=12.0, max_attempts=1, cooldown=1.0)

    def __init__(self, settings: CardFlipSettings, log: logging.Logger):
        self.settings = settings
        self.log = log
        self._armed = True
        self._phase = "idle"

    def reset(self) -> None:
        self._phase = "idle"

    def is_active(self, ctx: StepContext) -> bool:
        if not self.settings.enabled:
            return False
        visible = UiFlag.CARD_FLIP.value in ctx.obs.ui
        if not visible:
            self._armed = True
            self._phase = "idle"
            return False
        return self._armed

    def step(self, ctx: StepContext) -> WorkflowStatus:
        if self._phase == "idle":
            ctx.io.stop()
            target = self._target(ctx)
            self.log.info("翻牌：点击位置 %s", target)
            ctx.io.click(target)
            ctx.timers.wait("card_flip", 1.2)
            self._phase = "wait"
            return WorkflowStatus.RUNNING

        if not ctx.timers.ready("card_flip"):
            return WorkflowStatus.RUNNING
        self._armed = False
        self._phase = "idle"
        return WorkflowStatus.DONE

    def _target(self, ctx: StepContext) -> Point:
        purple = [
            entity
            for entity in ctx.obs.of(EntityRole.PICKUP)
            if entity.label == "purple_card"
        ]
        if purple and self.settings.purple_priority:
            return max(purple, key=lambda entity: entity.confidence).center

        brand = ctx.obs.first("card_flip_ui", EntityRole.UI)
        if brand is not None:
            return brand.center[0], max(0, brand.center[1] - 100)
        return ctx.obs.player_point()
