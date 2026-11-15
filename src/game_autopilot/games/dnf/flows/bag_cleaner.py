from __future__ import annotations

import logging
from typing import Optional

import cv2
import numpy as np

from ....core.session import StepContext, WorkflowStatus
from ....core.types import Point
from ....core.vision.ocr import TextItem, label_click_point
from ....core.vision.templates import match_best, read_image
from ..config import BagCleanerSettings

WINDOW_KEYWORDS = ("全选", "初始化", "分解修理机")
CONFIRM_KEYWORDS = ("确定要进行分解吗", "确定进行分解")
SELECT_LABEL = "全选"
DISMANTLE_LABEL = "分解"
CONFIRM_LABEL = "确认"
CANCEL_LABEL = "取消"


class BagCleaner:
    """逐帧处理背包已满：图标 → 全选 → 分解 → 关闭。"""

    def __init__(self, settings: BagCleanerSettings, log: logging.Logger):
        self.settings = settings
        self.log = log
        self._templates = []
        for path in settings.icon_templates:
            image = read_image(path)
            if image is not None:
                self._templates.append(image)
        self.enabled = bool(settings.enabled and self._templates)
        if settings.enabled and not self._templates:
            log.info("背包分解已启用，但未加载图标模板")
        self.reset()

    def reset(self) -> None:
        self._phase = "idle"
        self._deadline = 0.0
        self._button_deadline = 0.0
        self._cooldown_until = 0.0
        self._grid: Optional[tuple[int, int, int, int]] = None
        self._fill_before: Optional[float] = None

    @property
    def active(self) -> bool:
        return self._phase != "idle"

    def run(self, ctx: StepContext) -> WorkflowStatus:
        if not self.enabled:
            return WorkflowStatus.DONE
        ocr = ctx.services.ocr
        if ocr is None or not ocr.is_available():
            # OCR 不可用时点图标会打开一个无法操作的窗口，所以直接跳过。
            return WorkflowStatus.DONE
        now = ctx.frame.captured_at
        if now < self._cooldown_until:
            return WorkflowStatus.DONE

        if self._phase == "idle":
            return self._start(ctx, now)
        if self._phase == "wait_window":
            return self._wait_window(ctx, now)
        if self._phase == "select":
            return self._select(ctx)
        if self._phase == "check_select":
            return self._check_select(ctx, now)
        if self._phase == "confirm":
            return self._confirm(ctx, now)
        if self._phase == "settle":
            return self._settle(ctx)
        if self._phase == "close":
            return self._close(ctx, now)
        return WorkflowStatus.DONE

    # ---------- 流程阶段 ----------

    def _start(self, ctx: StepContext, now: float) -> WorkflowStatus:
        icon = self._find_icon(ctx.frame.image)
        if icon is None:
            return WorkflowStatus.DONE

        dets = self._ocr(ctx)
        if self._is_window_open(dets):
            self.log.info("分解窗口已经打开")
            self._grid = self._grid_rect(dets)
            self._fill_before = self._grid_fill(ctx.frame.image, self._grid)
            self._phase = "select"
            return WorkflowStatus.RUNNING

        self.log.info("检测到背包已满图标，位置 %s", icon)
        ctx.io.click(icon)
        ctx.timers.wait("bag_settle", 0.35)
        self._deadline = now + self.settings.open_timeout
        self._phase = "wait_window"
        return WorkflowStatus.RUNNING

    def _wait_window(self, ctx: StepContext, now: float) -> WorkflowStatus:
        if not ctx.timers.ready("bag_settle"):
            return WorkflowStatus.RUNNING
        if not self._poll_ready(ctx):
            return WorkflowStatus.RUNNING
        dets = self._ocr(ctx)
        if self._is_window_open(dets):
            self.log.info("分解窗口已打开")
            self._grid = self._grid_rect(dets)
            self._fill_before = self._grid_fill(ctx.frame.image, self._grid)
            self._phase = "select"
            return WorkflowStatus.RUNNING
        if now >= self._deadline:
            self.log.warning("已点击背包图标，但未等到分解窗口")
            return self._fail(now)
        return WorkflowStatus.RUNNING

    def _select(self, ctx: StepContext) -> WorkflowStatus:
        if not self._poll_ready(ctx):
            return WorkflowStatus.RUNNING
        dets = self._ocr(ctx)
        point = self._label_point(dets, SELECT_LABEL)
        if point is None:
            self.log.warning("分解窗口：未找到「全选」，准备关闭")
            self._phase = "close"
            return WorkflowStatus.RUNNING
        ctx.io.click(point)
        ctx.timers.wait("bag_settle", 0.35)
        self._button_deadline = ctx.frame.captured_at + 2.0
        self._phase = "check_select"
        return WorkflowStatus.RUNNING

    def _check_select(self, ctx: StepContext, now: float) -> WorkflowStatus:
        if not ctx.timers.ready("bag_settle"):
            return WorkflowStatus.RUNNING
        after = self._grid_fill(ctx.frame.image, self._grid)
        if (
            self._fill_before is not None
            and after is not None
            and after <= self._fill_before + 0.02
        ):
            self.log.info("背包：没有可分解的装备，准备关闭")
            self._phase = "close"
            return WorkflowStatus.RUNNING

        if not self._poll_ready(ctx):
            return WorkflowStatus.RUNNING
        dets = self._ocr(ctx)
        point = self._dismantle_button(dets)
        if point is None:
            if now >= self._button_deadline:
                self.log.warning("分解窗口：未找到「分解」按钮，准备关闭")
                self._phase = "close"
                return WorkflowStatus.RUNNING
            return WorkflowStatus.RUNNING
        ctx.io.click(point)
        ctx.timers.wait("bag_settle", 0.35)
        self._deadline = now + 2.0
        self._phase = "confirm"
        return WorkflowStatus.RUNNING

    def _confirm(self, ctx: StepContext, now: float) -> WorkflowStatus:
        if not ctx.timers.ready("bag_settle"):
            return WorkflowStatus.RUNNING
        if self._poll_ready(ctx):
            dets = self._ocr(ctx)
            if self._is_confirm_dialog(dets):
                point = self._exact_button(dets, CONFIRM_LABEL)
                if point is not None:
                    self.log.info("分解确认框：已点击「确认」")
                    ctx.io.click(point)
                    ctx.timers.wait("bag_disassemble", self.settings.disassemble_wait)
                    self._phase = "settle"
                    return WorkflowStatus.RUNNING
        if now >= self._deadline:
            # 没有弹确认框：仍要给分解动画留出完成时间。
            ctx.timers.wait("bag_disassemble", self.settings.disassemble_wait)
            self._phase = "settle"
        return WorkflowStatus.RUNNING

    def _settle(self, ctx: StepContext) -> WorkflowStatus:
        if not ctx.timers.ready("bag_disassemble"):
            return WorkflowStatus.RUNNING
        self._phase = "close"
        return WorkflowStatus.RUNNING

    def _close(self, ctx: StepContext, now: float) -> WorkflowStatus:
        ctx.io.press("cancel")
        self.log.info("背包流程结束，已关闭窗口")
        self._cooldown_until = now + self.settings.cooldown
        self.reset()
        return WorkflowStatus.DONE

    def _fail(self, now: float) -> WorkflowStatus:
        self._cooldown_until = now + self.settings.cooldown
        self.reset()
        return WorkflowStatus.FAILED

    # ---------- 识别 ----------

    def _find_icon(self, image) -> Optional[Point]:
        best: Optional[tuple[float, Point]] = None
        for template in self._templates:
            found = match_best(image, template, self.settings.match_threshold)
            if found is None:
                continue
            if best is None or found[0] > best[0]:
                best = found
        if best is not None:
            self.log.debug("背包图标匹配度 %.3f，位置 %s", best[0], best[1])
        return best[1] if best is not None else None

    @staticmethod
    def _is_window_open(dets: list[TextItem]) -> bool:
        text = "".join(item.text for item in dets)
        return SELECT_LABEL in text and (
            "初始化" in text or DISMANTLE_LABEL in text
        )

    @staticmethod
    def _is_confirm_dialog(dets: list[TextItem]) -> bool:
        text = "".join(item.text for item in dets)
        if any(keyword in text for keyword in CONFIRM_KEYWORDS):
            return True
        return "公告" in text and CONFIRM_LABEL in text and CANCEL_LABEL in text

    @staticmethod
    def _label_point(dets: list[TextItem], label: str) -> Optional[Point]:
        fallback = None
        for item in dets:
            text = item.text.strip()
            if label not in text:
                continue
            point = label_click_point(text, item.bbox, label)
            if point is None:
                continue
            if text == label:
                return point
            if fallback is None:
                fallback = point
        return fallback

    @staticmethod
    def _exact_button(dets: list[TextItem], label: str) -> Optional[Point]:
        for item in dets:
            if item.text.strip() != label:
                continue
            point = label_click_point(item.text.strip(), item.bbox, label)
            if point is not None:
                return point
        return None

    @staticmethod
    def _dismantle_button(dets: list[TextItem]) -> Optional[Point]:
        candidates = []
        for item in dets:
            text = item.text.strip()
            if text != DISMANTLE_LABEL:
                continue
            point = label_click_point(text, item.bbox, DISMANTLE_LABEL)
            if point is not None:
                candidates.append((item.bbox[1], point))
        if not candidates:
            return None
        return max(candidates, key=lambda entry: entry[0])[1]

    @staticmethod
    def _grid_rect(dets: list[TextItem]) -> Optional[tuple[int, int, int, int]]:
        select_box = None
        init_box = None
        dismantle_box = None
        for item in dets:
            text = item.text.strip()
            box = item.bbox
            if select_box is None and SELECT_LABEL in text:
                select_box = box
            elif init_box is None and "初始化" in text:
                init_box = box
            elif text == DISMANTLE_LABEL and (
                dismantle_box is None or box[1] > dismantle_box[1]
            ):
                dismantle_box = box
        if select_box is None or dismantle_box is None:
            return None
        x0 = int(min(select_box[0], init_box[0] if init_box else select_box[0]))
        x1 = int(max(select_box[2], init_box[2] if init_box else select_box[2]))
        y0 = int(select_box[3]) + 6
        y1 = int(dismantle_box[1]) - 6
        if x1 - x0 < 20 or y1 - y0 < 20:
            return None
        return x0, y0, x1, y1

    @staticmethod
    def _grid_fill(image, rect: Optional[tuple[int, int, int, int]]) -> Optional[float]:
        if image is None or rect is None:
            return None
        x0, y0, x1, y1 = rect
        region = image[max(0, y0) : y1, max(0, x0) : x1]
        if region.size == 0:
            return None
        hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
        colorful = (hsv[:, :, 1] > 110) & (hsv[:, :, 2] > 90)
        return float(colorful.mean())

    # ---------- 公共辅助 ----------

    def _ocr(self, ctx: StepContext) -> list[TextItem]:
        ocr = ctx.services.ocr
        if ocr is None or not ocr.is_available():
            return []
        try:
            return list(ocr.read(ctx.frame.image))
        except Exception as error:
            self.log.warning("背包 OCR 失败：%s", error)
            return []

    @staticmethod
    def _poll_ready(ctx: StepContext, interval: float = 0.35) -> bool:
        if not ctx.timers.ready("bag_poll"):
            return False
        ctx.timers.wait("bag_poll", interval)
        return True
