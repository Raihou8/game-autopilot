from __future__ import annotations

import re
from typing import Optional

import cv2

from ....core.session import StepContext, WorkflowPolicy, WorkflowStatus
from ....core.vision.ocr import TextItem
from ..character_history import DailyCharacterLog
from ..config import DnfConfig, DungeonMode
from ..rotation import CharacterRotation
from ..session import DnfSession
from . import screens
from .mystery_shop import MysteryShop
from .pickup import PlayerStillness


class CharacterSwitcher:
    """在选角页面基于 OCR 扫描角色。"""

    def __init__(self, config: DnfConfig, history: Optional[DailyCharacterLog], log):
        self._fatigue = config.dungeon.fatigue
        self._log = log
        self._history = history
        self.last_pick: Optional[dict] = None
        self.all_farmed = False
        self._unusable: list[dict] = []

    def mark_unusable(self, position, name: str = "", reason: str = "") -> None:
        if not position:
            return
        self._unusable.append(
            {
                "position": (int(position[0]), int(position[1])),
                "name": name,
                "reason": reason,
            }
        )

    def _is_unusable(self, position) -> bool:
        for item in self._unusable:
            x, y = item["position"]
            if abs(position[0] - x) <= 60 and abs(position[1] - y) <= 60:
                return True
        return False

    def scan(self, ctx: StepContext, dets: list[TextItem]):
        image = ctx.frame.image
        ocr = ctx.services.ocr
        fresh: list[dict] = []
        skipped = low_power = unusable = 0

        for item in dets:
            raw = item.text.strip()
            match = screens.FATIGUE_PATTERN.match(raw)
            if not match:
                continue
            base, bonus = int(match.group(1)), int(match.group(2))
            x1, y1, _x2, _y2 = item.bbox
            center = (int(item.center[0]), max(0, int(y1) - 30))
            entry = {
                "text": raw,
                "center": center,
                "base": base,
                "bonus": bonus,
                "power": self._power_above(dets, item, image, ocr),
                "name": self._card_name_near(dets, item),
            }
            if base <= 0:
                continue
            if entry["power"] is None or entry["power"] < self._fatigue.min_power:
                low_power += 1
                self._log.info(
                    "跳过数值不足的角色：%s %s（名望 %s < %s）",
                    entry["name"] or "未知名字",
                    entry["text"],
                    entry["power"],
                    self._fatigue.min_power,
                )
                continue
            if self._history is not None and self._history.is_farmed(None, entry["name"]):
                skipped += 1
                self._log.info(
                    "跳过今天已刷过的角色：%s %s", entry["name"] or "未知名字", entry["text"]
                )
                continue
            if self._is_unusable(center):
                unusable += 1
                self._log.info(
                    "跳过进不去的角色：%s %s", entry["name"] or "未知名字", entry["text"]
                )
                continue
            fresh.append(entry)

        self.all_farmed = False
        candidates = [
            entry for entry in fresh if entry["base"] >= self._fatigue.min_to_switch
        ]
        if candidates:
            return max(candidates, key=lambda entry: entry["base"]), False

        if skipped:
            self.all_farmed = True
            self._log.info("选角页面上读到的角色今天都刷过了（%d 个）", skipped)
            return None, True
        if fresh:
            self._log.warning("读到的角色疲劳都不满 %s", self._fatigue.min_to_switch)
        elif low_power:
            self._log.warning("读到的角色名望都不够 %s", self._fatigue.min_power)
        elif unusable:
            self._log.warning("读到的角色本次都标记为进不去")
        else:
            self._log.warning("选角页面没有识别到可用角色")
        return None, False

    @staticmethod
    def _card_name_near(dets: list[TextItem], marker: TextItem) -> str:
        mx, my = marker.center
        candidates: list[tuple[int, str]] = []
        for item in dets:
            if item is marker:
                continue
            raw = item.text.strip()
            if not raw or re.fullmatch(r"[\d,]+", raw):
                continue
            dy = my - item.center[1]
            if 0 < dy <= 130 and abs(item.center[0] - mx) <= 130:
                candidates.append((dy, raw))
        if not candidates:
            return ""
        candidates.sort(key=lambda entry: entry[0])
        name = candidates[1][1] if len(candidates) > 1 else candidates[0][1]
        return re.sub(r"^\d{1,3}\s*级\s*", "", name).strip()

    def _power_above(self, dets, marker: TextItem, image, ocr) -> Optional[int]:
        mx, my = marker.center
        best = None
        for item in dets:
            if item is marker:
                continue
            raw = item.text.strip()
            if not screens.POWER_PATTERN.match(raw):
                continue
            dy = my - item.center[1]
            if 0 < dy <= 130 and abs(item.center[0] - mx) <= 160:
                if best is None or dy < best[0]:
                    best = (dy, item, int(raw.replace(",", "")), raw)
        if best is None:
            return None
        _dy, item, value, raw = best
        digits = sum(char.isdigit() for char in raw)
        low_confidence = float(item.confidence or 0.0) < 0.8
        if ocr is not None and ocr.is_available() and (low_confidence or digits < 5):
            refined = self._ocr_number_crop(image, item, ocr)
            if refined is not None:
                return refined
        return value

    @staticmethod
    def _ocr_number_crop(image, item: TextItem, ocr) -> Optional[int]:
        x1, y1, x2, y2 = item.bbox
        pad = 3
        crop = image[max(0, y1 - pad) : y2 + pad, max(0, x1 - pad) : x2 + pad]
        if crop.size == 0:
            return None
        best = None
        for scale in (2, 3, 4):
            scaled = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            for found in ocr.read(scaled):
                raw = found.text.strip()
                if not re.fullmatch(r"[\d,]{5,}", raw):
                    continue
                confidence = float(found.confidence or 0.0)
                if best is None or confidence > best[0]:
                    best = (confidence, int(raw.replace(",", "")))
        return best[1] if best else None


class CharacterSwitchWorkflow:
    """返回城镇、打开选角页面、按疲劳/名望选人并进入游戏。"""

    id = "character_switch"
    display_name = "换角色"
    policy = WorkflowPolicy(priority=70, timeout=180.0, max_attempts=1, cooldown=1.0)

    F12_RETRIES = 3
    MENU_RETRIES = 5

    def __init__(
        self,
        config: DnfConfig,
        session: DnfSession,
        switcher: CharacterSwitcher,
        shop: MysteryShop,
        rotation: Optional[CharacterRotation],
        history: Optional[DailyCharacterLog],
        log,
    ):
        self._cfg = config.dungeon
        self._target = screens.target_name(config)
        self._white_map = config.dungeon.mode == DungeonMode.WHITE_MAP
        self._minimap_region = config.white_map.minimap.region
        self._session = session
        self._switcher = switcher
        self._shop = shop
        self._rotation = rotation
        self._history = history
        self._log = log
        self._pickup_stillness = PlayerStillness(
            self._cfg.prompt.pickup_still_frames, self._cfg.prompt.pickup_still_radius
        )
        self.reset()

    def reset(self) -> None:
        self._phase = "prepare"
        self._deadline = 0.0
        self._menu_attempts = 0
        self._f12_attempts = 0
        self._pickup_done = False
        self._pickup_waiting = False
        self._pickup_stillness.reset()
        self._prompt_since = 0.0
        self._pick = None
        self._scan_attempts = 0

    def is_active(self, ctx: StepContext) -> bool:
        return self._session.switch_requested

    def step(self, ctx: StepContext) -> WorkflowStatus:
        ocr = ctx.services.ocr
        if ocr is None or not ocr.is_available():
            self._log.error("OCR 不可用，无法换角色")
            ctx.request_stop("OCR 不可用")
            return WorkflowStatus.DONE

        phase = self._phase
        if phase == "prepare":
            return self._prepare(ctx)
        if phase == "return_town":
            return self._return_town(ctx)
        if phase == "wait_town":
            return self._wait_town(ctx)
        if phase == "open_menu":
            return self._open_menu(ctx)
        if phase == "wait_select":
            return self._wait_select(ctx)
        if phase == "scan":
            return self._scan(ctx)
        if phase == "activate":
            return self._activate(ctx)
        if phase == "wait_ingame":
            return self._wait_ingame(ctx)
        return WorkflowStatus.DONE

    # ---------- 流程阶段 ----------

    def _prepare(self, ctx: StepContext) -> WorkflowStatus:
        ctx.io.stop()
        ctx.io.release_all()
        if self._shop.run(ctx) == WorkflowStatus.RUNNING:
            return WorkflowStatus.RUNNING
        self._log.info("开始换角色：%s", self._session.switch_reason or "未说明")
        self._phase = "return_town"
        return WorkflowStatus.RUNNING

    def _return_town(self, ctx: StepContext) -> WorkflowStatus:
        if not ctx.timers.ready("switch_phase_wait"):
            return WorkflowStatus.RUNNING
        if not self._poll(ctx, 0.6):
            return WorkflowStatus.RUNNING
        dets = self._read(ctx)
        now = ctx.frame.captured_at

        if self._in_dungeon(ctx, dets):
            if not screens.is_continue_prompt(dets):
                if self._prompt_since == 0.0:
                    self._prompt_since = now
                if now - self._prompt_since > 6.0:
                    return self._fail(ctx, "看不到通关提示，F12 无效")
                return WorkflowStatus.RUNNING
            self._prompt_since = 0.0
            if not self._pickup_done:
                if not self._pickup_still(ctx):
                    return WorkflowStatus.RUNNING
                ctx.io.press("pickup")
                self._pickup_done = True
                ctx.timers.wait("switch_phase_wait", 1.0)
                return WorkflowStatus.RUNNING
            self._f12_attempts += 1
            self._log.info("在副本内，按 F12 返回城镇（第 %d/%d 次）", self._f12_attempts, self.F12_RETRIES)
            ctx.io.press("return_town")
            self._deadline = now + 10.0
            self._phase = "wait_town"
            return WorkflowStatus.RUNNING

        if screens.is_select_screen(dets):
            self._phase = "scan"
            return WorkflowStatus.RUNNING
        self._menu_attempts = 0
        self._phase = "open_menu"
        return WorkflowStatus.RUNNING

    def _wait_town(self, ctx: StepContext) -> WorkflowStatus:
        if not self._poll(ctx, 0.5):
            return WorkflowStatus.RUNNING
        dets = self._read(ctx)
        now = ctx.frame.captured_at
        if screens.is_select_screen(dets):
            self._phase = "scan"
            return WorkflowStatus.RUNNING
        if screens.is_town(dets) and not self._in_dungeon(ctx, dets):
            self._log.info("已回到城镇")
            self._menu_attempts = 0
            self._phase = "open_menu"
            return WorkflowStatus.RUNNING
        if now >= self._deadline:
            if self._f12_attempts < self.F12_RETRIES:
                self._log.warning("按 F12 后没等到城镇，重试")
                self._phase = "return_town"
                return WorkflowStatus.RUNNING
            return self._fail(ctx, "F12 回城失败")
        return WorkflowStatus.RUNNING

    def _open_menu(self, ctx: StepContext) -> WorkflowStatus:
        if not ctx.timers.ready("switch_phase_wait"):
            return WorkflowStatus.RUNNING
        if not self._poll(ctx, 0.6):
            return WorkflowStatus.RUNNING
        dets = self._read(ctx)
        now = ctx.frame.captured_at

        if screens.is_select_screen(dets):
            self._phase = "scan"
            return WorkflowStatus.RUNNING
        if self._in_dungeon(ctx, dets):
            self._phase = "return_town"
            return WorkflowStatus.RUNNING

        if screens.is_game_menu(dets):
            point = screens.find_menu_item_point(dets, "选择角色")
            if point is not None:
                self._log.info("点击游戏菜单「选择角色」")
                ctx.io.click(point)
                ctx.timers.wait("switch_phase_wait", 1.2)
                self._deadline = now + 15.0
                self._phase = "wait_select"
                return WorkflowStatus.RUNNING
            self._log.warning("游戏菜单里没找到「选择角色」，关闭菜单重试")
            ctx.io.press("cancel")
            ctx.timers.wait("switch_phase_wait", 0.8)
            self._menu_attempts += 1
            if self._menu_attempts > self.MENU_RETRIES:
                return self._stop(ctx, "连续多次进不了选角页面")
            return WorkflowStatus.RUNNING

        if self._menu_attempts > self.MENU_RETRIES:
            return self._stop(ctx, "连续多次打不开游戏菜单")
        self._log.info("按 ESC 打开游戏菜单")
        ctx.io.press("cancel")
        self._menu_attempts += 1
        ctx.timers.wait("switch_phase_wait", 0.9)
        return WorkflowStatus.RUNNING

    def _wait_select(self, ctx: StepContext) -> WorkflowStatus:
        if not ctx.timers.ready("switch_phase_wait"):
            return WorkflowStatus.RUNNING
        if not self._poll(ctx, 0.5):
            return WorkflowStatus.RUNNING
        dets = self._read(ctx)
        if screens.is_select_screen(dets):
            self._phase = "scan"
            return WorkflowStatus.RUNNING
        if ctx.frame.captured_at >= self._deadline:
            self._menu_attempts += 1
            if self._menu_attempts > self.MENU_RETRIES:
                return self._stop(ctx, "选了「选择角色」但进不了选角页面")
            self._log.warning("没进到选角页面，ESC 关/开菜单重试")
            ctx.io.press("cancel")
            ctx.timers.wait("switch_phase_wait", 0.5)
            ctx.io.press("cancel")
            ctx.timers.wait("switch_phase_wait", 0.5)
            self._phase = "open_menu"
        return WorkflowStatus.RUNNING

    def _scan(self, ctx: StepContext) -> WorkflowStatus:
        if not ctx.timers.ready("switch_phase_wait"):
            return WorkflowStatus.RUNNING
        dets = self._read(ctx)
        pick, all_farmed = self._switcher.scan(ctx, dets)
        if pick is not None:
            self._scan_attempts = 0
            self._pick = pick
            self._log.info(
                "选择角色：%s（疲劳 %s，名望 %s），点击 %s",
                pick["name"] or "未知名字",
                pick["text"],
                pick["power"],
                pick["center"],
            )
            self._phase = "activate"
            return WorkflowStatus.RUNNING
        if all_farmed:
            return self._stop(ctx, "今天读到的角色都已刷完")
        if self._scan_attempts < 3:
            self._scan_attempts += 1
            self._log.warning(
                "选角页面没有认出可用角色，稍后重试（%d/3）", self._scan_attempts
            )
            ctx.timers.wait("switch_phase_wait", 1.0)
            return WorkflowStatus.RUNNING
        return self._fail(ctx, "选角页面没有可用角色")

    def _activate(self, ctx: StepContext) -> WorkflowStatus:
        ctx.io.click(self._pick["center"], double=True)
        ctx.timers.wait("switch_phase_wait", 1.2)
        self._deadline = ctx.frame.captured_at + 25.0
        self._phase = "wait_ingame"
        return WorkflowStatus.RUNNING

    def _wait_ingame(self, ctx: StepContext) -> WorkflowStatus:
        if not ctx.timers.ready("switch_phase_wait"):
            return WorkflowStatus.RUNNING
        if not self._poll(ctx, 0.5):
            return WorkflowStatus.RUNNING
        dets = self._read(ctx)
        if self._in_dungeon(ctx, dets) or (
            screens.is_town(dets) and not screens.is_select_screen(dets)
        ):
            return self._success(ctx, dets)

        if ctx.frame.captured_at >= self._deadline:
            if self._pick is not None:
                self._switcher.mark_unusable(
                    self._pick.get("center"), self._pick.get("name", ""), "双击后没进游戏"
                )
            return self._fail(ctx, "双击角色后没有进入游戏")
        return WorkflowStatus.RUNNING

    # ---------- 结果处理 ----------

    def _success(self, ctx: StepContext, dets: list[TextItem]) -> WorkflowStatus:
        pick = self._pick or {}
        self._session.last_pick = pick
        self._switcher.last_pick = pick
        if self._history is not None and self._session.switch_reason != "启动选角":
            self._history.mark_farmed(
                pick.get("center"), pick.get("name", ""), pick.get("text", "")
            )

        role = None
        if self._rotation is not None:
            role = self._rotation.activate(
                pick.get("name", ""),
                advance_if_unknown=self._session.switch_reason != "启动选角",
            )
        self._session.apply_role(role)
        self._session.clear_switch()
        self._session.entry_required = True
        self._session.switch_failures = 0
        self._session.switch_deadline = (
            ctx.frame.captured_at + self._cfg.fallback.entry_timeout
        )

        ad_point = screens.find_ad_confirm(dets)
        if ad_point is not None:
            self._log.info("关闭每日广告弹窗")
            ctx.io.click(ad_point)
            ctx.timers.wait("switch_phase_wait", 0.5)

        if self._history is not None:
            self._log.info(self._history.summary())
        self._log.info("换角色完成，准备进入副本")
        return WorkflowStatus.DONE

    def _stop(self, ctx: StepContext, reason: str) -> WorkflowStatus:
        self._session.clear_switch()
        self._session.switch_deadline = None
        self._session.reset_runs()
        self._log.error("%s，停止程序", reason)
        ctx.request_stop(reason)
        return WorkflowStatus.DONE

    def _fail(self, ctx: StepContext, reason: str) -> WorkflowStatus:
        self._session.clear_switch()
        self._session.switch_deadline = None
        self._session.reset_runs()
        failures = self._session.note_switch_failure()
        self._log.error("换角色失败（第 %d 次）：%s", failures, reason)
        if failures >= 3:
            ctx.request_stop("连续换角色失败")
        return WorkflowStatus.DONE

    # ---------- 辅助 ----------

    def _pickup_still(self, ctx: StepContext) -> bool:
        """按右 Ctrl 前确认角色已经停下，避免移动打断掉落聚集。"""
        ctx.io.stop()
        if self._pickup_stillness.update(ctx):
            return True
        timeout = self._cfg.prompt.pickup_still_timeout
        if timeout <= 0:
            return False
        if not self._pickup_waiting:
            self._pickup_waiting = True
            ctx.timers.wait("switch_pickup_wait", timeout)
            return False
        if not ctx.timers.ready("switch_pickup_wait"):
            return False
        self._log.warning(
            "等待角色停稳超时（%.1fs，%s），仍然发送拾取键",
            timeout,
            "未检测到角色"
            if self._pickup_stillness.last_center is None
            else "角色位置仍在变化",
        )
        return True

    def _poll(self, ctx: StepContext, interval: float) -> bool:
        if not ctx.timers.ready("switch_poll"):
            return False
        ctx.timers.wait("switch_poll", interval)
        return True

    def _read(self, ctx: StepContext) -> list[TextItem]:
        ocr = ctx.services.ocr
        if ocr is None or not ocr.is_available():
            return []
        try:
            return list(ocr.read(ctx.frame.image))
        except Exception as error:
            self._log.warning("换角色 OCR 失败：%s", error)
            return []

    def _in_dungeon(self, ctx: StepContext, dets: list[TextItem]) -> bool:
        return screens.in_dungeon(
            ctx.frame.image,
            dets,
            self._target,
            minimap=self._white_map,
            minimap_region=self._minimap_region,
        )
