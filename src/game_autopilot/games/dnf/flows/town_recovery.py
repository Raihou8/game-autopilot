from __future__ import annotations

from ....core.observation import EntityRole
from ....core.session import StepContext, WorkflowPolicy, WorkflowStatus
from ....core.vision.ocr import TextItem
from ..config import DnfConfig, DungeonMode
from ..session import DnfSession
from . import screens
from .mystery_shop import MysteryShop


class TownRecoveryWorkflow:
    """周期性识别城镇/选角页面，并请求进图或换角色。"""

    id = "town_recovery"
    display_name = "城镇恢复"
    quiet_done = True

    def __init__(self, config: DnfConfig, session: DnfSession, switcher, log):
        self._cfg = config.dungeon
        self._target = screens.target_name(config)
        self._white_map = config.dungeon.mode == DungeonMode.WHITE_MAP
        self._minimap_region = config.white_map.minimap.region
        self._session = session
        self._switcher = switcher
        self._log = log
        self.policy = WorkflowPolicy(
            priority=30,
            timeout=30.0,
            max_attempts=1,
            cooldown=max(0.0, config.dungeon.town_recovery.interval),
        )

    def reset(self) -> None:
        pass

    def is_active(self, ctx: StepContext) -> bool:
        if self._session.switch_requested or self._session.entry_required:
            return False
        if ctx.obs.has(EntityRole.ENEMY):
            return False
        return True

    def step(self, ctx: StepContext) -> WorkflowStatus:
        dets = self._read(ctx)
        now = ctx.frame.captured_at

        deadline = self._session.switch_deadline
        if deadline is not None and now >= deadline:
            if self._in_dungeon(ctx, dets):
                self._session.switch_deadline = None
            else:
                self._session.switch_deadline = None
                pick = self._session.last_pick
                if pick and self._switcher is not None:
                    self._switcher.mark_unusable(
                        pick.get("center"), pick.get("name", ""), "换号后未进图"
                    )
                self._log.warning("换角色后迟迟没有进图，跳过该角色")
                self._session.note_switch_failure()
                self._session.request_switch("换号后未进图")
                return WorkflowStatus.DONE

        if self._in_dungeon(ctx, dets):
            return WorkflowStatus.DONE
        if screens.is_select_screen(dets):
            self._log.info("停留在选角页面，交给换角色流程")
            self._session.request_switch("停留在选角页面")
            return WorkflowStatus.DONE
        if screens.is_town(dets) or screens.is_selection_open(dets) or screens.is_game_menu(dets):
            if not self._session.entry_required:
                self._log.info("检测到城镇/选图界面，准备进入副本")
                self._session.entry_required = True
            return WorkflowStatus.DONE
        return WorkflowStatus.DONE

    def _in_dungeon(self, ctx: StepContext, dets: list[TextItem]) -> bool:
        return screens.in_dungeon(
            ctx.frame.image,
            dets,
            self._target,
            minimap=self._white_map,
            minimap_region=self._minimap_region,
        )

    def _read(self, ctx: StepContext) -> list[TextItem]:
        ocr = ctx.services.ocr
        if ocr is None or not ocr.is_available():
            return []
        try:
            return list(ocr.read(ctx.frame.image))
        except Exception as error:
            self._log.warning("城镇恢复 OCR 失败：%s", error)
            return []
