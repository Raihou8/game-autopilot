from __future__ import annotations

import re
from typing import Optional

from ....core.recovery.stuck import frame_motion, to_motion_sample
from ....core.session import StepContext, WorkflowPolicy, WorkflowStatus
from ....core.types import Direction
from ....core.vision.ocr import TextItem
from ..config import DnfConfig, DungeonMode
from ..session import DnfSession
from . import screens


class DungeonEntryWorkflow:
    """城镇 → 世界地图 → 目标副本 → 校验，全程不使用阻塞 sleep。"""

    id = "dungeon_entry"
    display_name = "进入副本"
    policy = WorkflowPolicy(priority=60, timeout=240.0, max_attempts=1, cooldown=0.5)

    MAX_ATTEMPTS = 5
    MENU_ATTEMPTS = 3

    def __init__(self, config: DnfConfig, session: DnfSession, log):
        self._cfg = config.dungeon
        self._target = screens.target_name(config)
        self._white_map = config.dungeon.mode == DungeonMode.WHITE_MAP
        self._minimap_region = config.white_map.minimap.region
        self._session = session
        self._log = log
        self._motion_threshold = config.stuck_recovery.motion_threshold
        self._sample_width = config.stuck_recovery.sample_width
        self._crop_top = config.stuck_recovery.crop_top_ratio
        self._crop_bottom = config.stuck_recovery.crop_bottom_ratio
        self.reset()

    def reset(self) -> None:
        self._phase = "check"
        self._attempts = 0
        self._menu_attempts = 0
        self._deadline = 0.0
        self._walk_started = False
        self._walk_start = 0.0
        self._prev_sample = None
        self._still = 0
        self._next_ocr = 0.0

    def is_active(self, ctx: StepContext) -> bool:
        return self._session.entry_required and not self._session.switch_requested

    def step(self, ctx: StepContext) -> WorkflowStatus:
        deadline = self._session.switch_deadline
        if deadline is not None and ctx.frame.captured_at >= deadline:
            dets = self._read(ctx)
            self._session.switch_deadline = None
            if not self._in_dungeon(ctx, dets):
                self._session.note_switch_failure()
                self._log.warning("换角色后 %.0f 秒仍未进图，跳过该角色", self._cfg.fallback.entry_timeout)
                self._session.request_switch("换号后未进图")
                return WorkflowStatus.DONE

        ocr = ctx.services.ocr
        if ocr is None or not ocr.is_available():
            self._log.error("OCR 不可用，无法自动进图")
            ctx.request_stop("OCR 不可用")
            return WorkflowStatus.DONE

        phase = self._phase
        if phase == "check":
            return self._check(ctx)
        if phase == "wait_unknown":
            return self._wait_unknown(ctx)
        if phase == "menu":
            return self._menu(ctx)
        if phase == "world_map":
            return self._world_map(ctx)
        if phase == "after_teleport":
            return self._after_teleport(ctx)
        if phase == "walk_left":
            return self._walk_left(ctx)
        if phase == "space_enter":
            return self._space_enter(ctx)
        if phase == "wait_enter":
            return self._wait_enter(ctx)
        if phase == "select_target":
            return self._select_target(ctx)
        if phase == "confirm_entry":
            return self._confirm_entry(ctx)
        if phase == "wait_leave":
            return self._wait_leave(ctx)
        if phase == "stuck_selection":
            return self._stuck_selection(ctx)
        if phase == "verify":
            return self._verify(ctx)
        if phase == "retry":
            return self._retry(ctx)
        return WorkflowStatus.DONE

    # ---------- 流程阶段 ----------

    def _check(self, ctx: StepContext) -> WorkflowStatus:
        if not self._poll(ctx, 0.25):
            return WorkflowStatus.RUNNING
        dets = self._read(ctx)
        if self._in_dungeon(ctx, dets):
            return self._success(ctx, "启动时已在副本内")
        if screens.is_select_screen(dets):
            self._log.info("当前在选角页面，交给换角色流程")
            self._session.request_switch("启动选角")
            return WorkflowStatus.DONE
        if screens.is_enter_prompt(dets):
            self._phase = "select_target"
            return WorkflowStatus.RUNNING
        if screens.is_world_map(dets):
            self._enter_world_map(ctx)
            return WorkflowStatus.RUNNING
        if not dets:
            # 黑屏/读条时绝不盲按 ESC，否则会把副本读条按成游戏设置面板。
            self._deadline = ctx.frame.captured_at + max(
                5.0, float(self._cfg.entry.load_timeout)
            )
            self._phase = "wait_unknown"
            return WorkflowStatus.RUNNING
        self._phase = "menu"
        return WorkflowStatus.RUNNING

    def _wait_unknown(self, ctx: StepContext) -> WorkflowStatus:
        if not self._poll(ctx, 0.5):
            return WorkflowStatus.RUNNING
        dets = self._read(ctx)
        if self._in_dungeon(ctx, dets):
            return self._success(ctx, "加载完成后确认已在副本内")
        if dets:
            self._phase = "check"
        elif ctx.frame.captured_at >= self._deadline:
            # 等不到 OCR 文字就放弃等待，回到正常流程。
            self._phase = "menu"
        return WorkflowStatus.RUNNING

    def _menu(self, ctx: StepContext) -> WorkflowStatus:
        ctx.io.stop()
        if not ctx.timers.ready("entry_phase_wait"):
            return WorkflowStatus.RUNNING
        if not self._poll(ctx, 0.6):
            return WorkflowStatus.RUNNING
        dets = self._read(ctx)

        if self._in_dungeon(ctx, dets):
            return self._success(ctx, "已在副本内")
        if screens.is_select_screen(dets):
            self._session.request_switch("启动选角")
            return WorkflowStatus.DONE
        if screens.is_enter_prompt(dets):
            self._phase = "select_target"
            return WorkflowStatus.RUNNING
        if screens.is_world_map(dets):
            self._enter_world_map(ctx)
            return WorkflowStatus.RUNNING

        if screens.is_game_menu(dets):
            point = screens.find_menu_item_point(dets, "世界地图")
            if point is not None:
                self._log.info("点击游戏菜单「世界地图」")
                ctx.io.click(point)
                self._menu_attempts = 0
                ctx.timers.wait("entry_phase_wait", 1.2)
                self._enter_world_map(ctx)
                return WorkflowStatus.RUNNING
            self._log.warning("游戏菜单里没找到「世界地图」，关闭菜单重试")
            ctx.io.press("cancel")
            ctx.timers.wait("entry_phase_wait", 0.8)
            return WorkflowStatus.RUNNING

        if self._menu_attempts >= self.MENU_ATTEMPTS:
            return self._fail(ctx, "打不开世界地图")
        self._log.info("不在世界地图/菜单，按 ESC 呼出游戏菜单")
        ctx.io.press("cancel")
        self._menu_attempts += 1
        ctx.timers.wait("entry_phase_wait", 0.9)
        return WorkflowStatus.RUNNING

    def _enter_world_map(self, ctx: StepContext) -> None:
        self._phase = "world_map"
        self._deadline = ctx.frame.captured_at + 10.0

    def _world_map(self, ctx: StepContext) -> WorkflowStatus:
        if not ctx.timers.ready("entry_phase_wait"):
            return WorkflowStatus.RUNNING
        if not self._poll(ctx, 0.5):
            return WorkflowStatus.RUNNING
        dets = self._read(ctx)

        if self._in_dungeon(ctx, dets):
            return self._success(ctx, "已在副本内")
        if screens.is_enter_prompt(dets):
            self._phase = "select_target"
            return WorkflowStatus.RUNNING
        if not screens.is_world_map(dets):
            if screens.is_town(dets):
                self._phase = "menu"
                return WorkflowStatus.RUNNING
            if ctx.frame.captured_at >= self._deadline:
                return self._fail(ctx, "世界地图没有打开")
            return WorkflowStatus.RUNNING

        point = screens.find_target_point(dets, self._target)
        if point is None:
            self._log.warning("世界地图里没找到目标副本「%s」", self._target)
            return self._switch(ctx, "世界地图找不到目标副本")

        self._log.info("点击世界地图里的目标副本")
        ctx.io.click(point)
        ctx.timers.wait("entry_phase_wait", 1.2)
        self._deadline = ctx.frame.captured_at + 5.0
        self._phase = "after_teleport"
        return WorkflowStatus.RUNNING

    def _after_teleport(self, ctx: StepContext) -> WorkflowStatus:
        if not ctx.timers.ready("entry_phase_wait"):
            return WorkflowStatus.RUNNING
        if not self._poll(ctx, 0.5):
            return WorkflowStatus.RUNNING
        dets = self._read(ctx)
        if self._in_dungeon(ctx, dets):
            return self._success(ctx, "传送后已在副本内")
        if screens.is_enter_prompt(dets):
            self._phase = "select_target"
            return WorkflowStatus.RUNNING
        if not screens.is_world_map(dets) or ctx.frame.captured_at >= self._deadline:
            self._begin_walk(ctx)
            return WorkflowStatus.RUNNING
        return WorkflowStatus.RUNNING

    def _begin_walk(self, ctx: StepContext) -> None:
        self._phase = "walk_left"
        self._walk_started = True
        self._walk_start = ctx.frame.captured_at
        self._prev_sample = None
        self._still = 0
        self._next_ocr = self._walk_start
        ctx.io.hold(Direction.LEFT)
        self._log.info("传送完成，向左走到副本门口")

    def _walk_left(self, ctx: StepContext) -> WorkflowStatus:
        now = ctx.frame.captured_at
        sample = to_motion_sample(
            ctx.frame.image, self._sample_width, self._crop_top, self._crop_bottom
        )
        motion = frame_motion(self._prev_sample, sample)
        self._prev_sample = sample

        if motion < self._motion_threshold:
            self._still += 1
        else:
            self._still = 0

        if now >= self._next_ocr:
            self._next_ocr = now + 0.6
            dets = self._read(ctx)
            if self._in_dungeon(ctx, dets):
                self._stop_walk(ctx)
                return self._success(ctx, "走位途中已进副本")
            if screens.is_enter_prompt(dets):
                self._stop_walk(ctx)
                self._phase = "select_target"
                return WorkflowStatus.RUNNING

        if (
            self._still >= self._cfg.entry.walk_still_samples
            and now - self._walk_start >= 0.4
        ) or now - self._walk_start >= self._cfg.entry.walk_left_timeout:
            self._stop_walk(ctx)
            self._log.info("向左走位结束，按空格进图")
            self._phase = "space_enter"
        return WorkflowStatus.RUNNING

    def _stop_walk(self, ctx: StepContext) -> None:
        if self._walk_started:
            ctx.io.stop()
            self._walk_started = False

    def _space_enter(self, ctx: StepContext) -> WorkflowStatus:
        if not ctx.timers.ready("entry_phase_wait"):
            return WorkflowStatus.RUNNING
        ctx.io.press("confirm")
        ctx.timers.wait("entry_phase_wait", 1.2)
        self._deadline = ctx.frame.captured_at + self._cfg.entry.load_timeout
        self._phase = "wait_enter"
        return WorkflowStatus.RUNNING

    def _wait_enter(self, ctx: StepContext) -> WorkflowStatus:
        if not ctx.timers.ready("entry_phase_wait"):
            return WorkflowStatus.RUNNING
        if not self._poll(ctx, 0.6):
            return WorkflowStatus.RUNNING
        dets = self._read(ctx)
        if self._in_dungeon(ctx, dets):
            return self._success(ctx, "已进入副本")
        if screens.is_enter_prompt(dets):
            self._phase = "select_target"
            return WorkflowStatus.RUNNING
        if screens.is_town(dets) or ctx.frame.captured_at >= self._deadline:
            self._dump_ocr(dets, "等不到「选择副本」界面")
            return self._fail(ctx, "等不到选择副本界面")
        return WorkflowStatus.RUNNING

    def _select_target(self, ctx: StepContext) -> WorkflowStatus:
        if not ctx.timers.ready("entry_phase_wait"):
            return WorkflowStatus.RUNNING
        if not self._poll(ctx, 0.4):
            return WorkflowStatus.RUNNING
        dets = self._read(ctx)

        if self._in_dungeon(ctx, dets):
            return self._success(ctx, "已进入副本")
        if not screens.is_enter_prompt(dets):
            if screens.is_world_map(dets):
                self._enter_world_map(ctx)
            else:
                self._phase = "menu"
            return WorkflowStatus.RUNNING

        point = screens.find_target_point(dets, self._target)
        if point is None:
            self._log.warning("选图界面里没找到目标副本「%s」", self._target)
            return self._switch(ctx, "选图界面找不到目标副本")

        self._log.info("点击目标副本")
        ctx.io.click(point)
        ctx.timers.wait("entry_phase_wait", 0.4)
        self._phase = "confirm_entry"
        return WorkflowStatus.RUNNING

    def _confirm_entry(self, ctx: StepContext) -> WorkflowStatus:
        if not ctx.timers.ready("entry_phase_wait"):
            return WorkflowStatus.RUNNING
        ctx.io.press("confirm")
        ctx.timers.wait("entry_phase_wait", 1.5)
        self._deadline = ctx.frame.captured_at + self._cfg.entry.selection_timeout
        self._phase = "wait_leave"
        return WorkflowStatus.RUNNING

    def _wait_leave(self, ctx: StepContext) -> WorkflowStatus:
        if not ctx.timers.ready("entry_phase_wait"):
            return WorkflowStatus.RUNNING
        if not self._poll(ctx, 0.5):
            return WorkflowStatus.RUNNING
        dets = self._read(ctx)
        if not screens.is_selection_open(dets):
            self._deadline = ctx.frame.captured_at + 5.0
            self._phase = "verify"
            return WorkflowStatus.RUNNING
        if ctx.frame.captured_at >= self._deadline:
            self._phase = "stuck_selection"
        return WorkflowStatus.RUNNING

    def _stuck_selection(self, ctx: StepContext) -> WorkflowStatus:
        panel = self._read_panel(ctx)
        reason = self._shortage(panel)
        dets = self._read(ctx)
        back = screens.find_exact_button(dets, ("返回城镇",))
        if back is not None:
            self._log.info("点击「返回城镇」")
            ctx.io.click(back)
            ctx.timers.wait("entry_phase_wait", 2.0)
        if reason:
            self._log.warning("%s，准备换角色", reason)
            return self._switch(ctx, reason)
        return self._fail(ctx, "选图界面停留超时")

    def _verify(self, ctx: StepContext) -> WorkflowStatus:
        if not self._poll(ctx, 0.5):
            return WorkflowStatus.RUNNING
        dets = self._read(ctx)
        if screens.is_town(dets) or screens.is_selection_open(dets):
            if ctx.frame.captured_at < self._deadline:
                return WorkflowStatus.RUNNING
            return self._fail(ctx, "仍在城镇或选图界面")
        self._check_dungeon_name(ctx, dets)
        return self._success(ctx, "进入副本并校验通过")

    def _retry(self, ctx: StepContext) -> WorkflowStatus:
        if not ctx.timers.ready("entry_retry"):
            return WorkflowStatus.RUNNING
        self._phase = "check"
        return WorkflowStatus.RUNNING

    # ---------- 辅助 ----------

    def _poll(self, ctx: StepContext, interval: float) -> bool:
        if not ctx.timers.ready("entry_poll"):
            return False
        ctx.timers.wait("entry_poll", interval)
        return True

    def _read(self, ctx: StepContext) -> list[TextItem]:
        ocr = ctx.services.ocr
        if ocr is None or not ocr.is_available():
            return []
        try:
            return list(ocr.read(ctx.frame.image))
        except Exception as error:
            self._log.warning("进图 OCR 失败：%s", error)
            return []

    def _in_dungeon(self, ctx: StepContext, dets: list[TextItem]) -> bool:
        if screens.in_dungeon(
            ctx.frame.image,
            dets,
            self._target,
            minimap=self._white_map,
            minimap_region=self._minimap_region,
        ):
            return True
        # 模型证据用于防止 OCR 还没读到右上角副本名时在副本里按 ESC。
        # 白图不能只看玩家：城镇/选图页也会检出玩家，必须等副本名或小地图。
        if not self._white_map and ctx.obs.player is not None:
            town_like = (
                screens.is_town(dets)
                or screens.is_select_screen(dets)
                or screens.is_game_menu(dets)
                or screens.is_world_map(dets)
                or screens.is_enter_prompt(dets)
            )
            if not town_like:
                return True
        return False

    def _success(self, ctx: StepContext, reason: str) -> WorkflowStatus:
        ctx.io.stop()
        self._session.entry_required = False
        self._session.entry_failures = 0
        self._session.switch_deadline = None
        self._log.info("%s", reason)
        return WorkflowStatus.DONE

    def _switch(self, ctx: StepContext, reason: str) -> WorkflowStatus:
        ctx.io.stop()
        if self._session.can_switch:
            self._log.warning("%s，换角色", reason)
            self._session.request_switch(reason)
        else:
            self._log.error("%s，且没有可轮换角色，停止程序", reason)
            ctx.request_stop(reason)
        return WorkflowStatus.DONE

    def _fail(self, ctx: StepContext, reason: str) -> WorkflowStatus:
        ctx.io.stop()
        self._attempts += 1
        self._log.warning("进入副本失败（第 %d/%d 次）：%s", self._attempts, self.MAX_ATTEMPTS, reason)
        if self._attempts >= self.MAX_ATTEMPTS:
            return self._switch(ctx, "连续进图失败")
        ctx.timers.wait("entry_retry", 1.5)
        self._phase = "retry"
        return WorkflowStatus.RUNNING

    def _dump_ocr(self, dets: list[TextItem], label: str) -> None:
        text = " | ".join(item.text.strip() for item in dets if item.text.strip())
        self._log.warning("%s。OCR 原文：%s", label, text or "（空）")

    def _check_dungeon_name(self, ctx: StepContext, dets: list[TextItem]) -> None:
        target = (self._target or "").strip()
        if not target:
            return
        core = target.replace(":", "：").split("：")[-1].strip()
        if not core:
            return
        screen = (ctx.frame.image.shape[1], ctx.frame.image.shape[0])
        top_right = [
            item.text.strip()
            for item in dets
            if screens.in_top_right(item, screen) and item.text.strip()
        ]
        joined = " ".join(top_right)
        if not joined:
            return
        if core in joined:
            self._log.info("进图校验通过：当前副本「%s」", joined)
            return
        self._session.wrong_dungeon = True
        self._log.error(
            "进错副本：右上角是「%s」，目标是「%s」；通关提示时会按 F12 回城重选",
            joined,
            core,
        )

    def _read_panel(self, ctx: StepContext) -> dict:
        result: dict = {"fatigue": None, "material": None}
        ocr = ctx.services.ocr
        if ocr is None or not ocr.is_available():
            return result
        region = self._cfg.entry.selection_panel_region or [0.040, 0.30, 0.250, 0.55]
        x, y, w, h = region
        image = ctx.frame.image
        ih, iw = image.shape[:2]
        crop = image[
            max(0, int(y * ih)) : min(ih, int((y + h) * ih)),
            max(0, int(x * iw)) : min(iw, int((x + w) * iw)),
        ]
        if crop.size == 0:
            return result
        import cv2

        crop = cv2.resize(crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        try:
            dets = ocr.read(crop)
        except Exception as error:
            self._log.warning("选图面板 OCR 失败：%s", error)
            return result
        texts = [item.text.strip() for item in dets if item.text.strip()]
        joined_text = " ".join(texts)
        if not joined_text:
            self._log.info("选图面板 OCR：没读出文字（区域可能不对）")
            return result
        self._log.info("选图面板 OCR 原文：%s", joined_text)

        def nums_after(text: str) -> list[int]:
            if ("（" in text or "(" in text) and not re.search(r"[)）]", text):
                return []
            return [int(value) for value in re.findall(r"\d{1,4}", text)]

        for label in ("消耗疲劳值", "疲劳值", "疲劳"):
            index = joined_text.find(label)
            if index < 0:
                continue
            nums = nums_after(joined_text[index + len(label) : index + len(label) + 24])
            if nums:
                result["fatigue"] = (nums[0], nums[1] if len(nums) > 1 else None)
            break

        scope = (
            joined_text[joined_text.find("进入条件") :]
            if "进入条件" in joined_text
            else joined_text
        )
        match = re.search(r"(\d{1,4})\s*个", scope)
        if match:
            held = nums_after(scope[match.end() : match.end() + 24])
            result["material"] = (int(match.group(1)), held[0] if held else None)
        return result

    @staticmethod
    def _shortage(panel: dict) -> Optional[str]:
        fatigue = panel.get("fatigue")
        material = panel.get("material")
        if fatigue and fatigue[1] is not None and fatigue[1] < fatigue[0]:
            return f"入场疲劳不足（需 {fatigue[0]}，剩 {fatigue[1]}）"
        if material and material[1] is not None and material[1] < material[0]:
            return f"入场材料不足（需 {material[0]}，持有 {material[1]}）"
        return None
