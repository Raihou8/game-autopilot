from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from ....core.session import StepContext, WorkflowStatus
from ....core.types import Point
from ....core.vision.ocr import TextItem
from ....core.vision.templates import crop_region, find_matches, read_image
from ..config import MysteryShopSettings

TITLE_KEYWORD = "神秘商店"
SHOP_BUTTON_KEYWORDS = ("一键出售", "全部修理", "出售", "购买", "修理")
NOTICE_KEYWORDS = ("正在使用神秘商店", "请稍后再进行操作")
CONFIRM_LABEL = "确认"
VERIFY_CHECKS = 3
VERIFY_INTERVAL = 0.4
MAX_ROUNDS = 12


class MysteryShop:
    """逐帧处理神秘商店。

    低阈值（0.5）模板匹配只在商店窗口内进行；窗口由标题和底部按钮行定位。
    全屏搜索会命中 HUD 图标（实测最高 0.93），从而点错位置。
    """

    def __init__(self, settings: MysteryShopSettings, log: logging.Logger):
        self.settings = settings
        self.log = log
        self._templates: list[tuple[str, np.ndarray]] = []
        for path in settings.templates:
            image = read_image(path)
            if image is not None:
                self._templates.append((Path(path).stem, image))
        self.enabled = bool(settings.enabled and self._templates)
        if settings.enabled and not self._templates:
            log.info("神秘商店已启用，但未加载物品模板")
        self.reset()

    def reset(self) -> None:
        self._phase = "idle"
        self._region: Optional[tuple[int, int, int, int]] = None
        self._empty = 0
        self._rounds = 0
        self._bought = 0
        self._cooldown_until = 0.0
        self._next_locate = 0.0

    @property
    def active(self) -> bool:
        return self._phase != "idle"

    def run(self, ctx: StepContext) -> WorkflowStatus:
        if not self.enabled:
            return WorkflowStatus.DONE
        now = ctx.frame.captured_at
        if now < self._cooldown_until:
            return WorkflowStatus.DONE

        if self._phase == "idle":
            return self._locate(ctx, now)
        if self._phase == "buy":
            return self._buy(ctx, now)
        if self._phase == "close":
            return self._close(ctx, now)
        return WorkflowStatus.DONE

    def _locate(self, ctx: StepContext, now: float) -> WorkflowStatus:
        # 结算期间会被反复调用（提示没推进时复查），用 check_interval 节流，
        # 避免逐帧跑全屏 OCR 把主循环拖慢。
        if now < self._next_locate:
            return WorkflowStatus.DONE
        self._next_locate = now + self.settings.check_interval

        dets = self._ocr(ctx)
        self._dismiss_notice(ctx, dets)
        title = next(
            (item for item in dets if item.text.strip() == TITLE_KEYWORD), None
        )
        if title is None:
            return WorkflowStatus.DONE

        self._region = self._shop_region(dets, ctx.frame.image)
        self._empty = 0
        self._rounds = 0
        self._bought = 0
        self._save(ctx.frame.image, "before")
        self.log.info(
            "检测到神秘商店（%s），区域=%s，模板 %d 个",
            title.text,
            self._region,
            len(self._templates),
        )
        self._phase = "buy"
        ctx.timers.wait("shop_round", 0.0)
        return WorkflowStatus.RUNNING

    def _buy(self, ctx: StepContext, now: float) -> WorkflowStatus:
        if not ctx.timers.ready("shop_round"):
            return WorkflowStatus.RUNNING

        centers = self.find_items(ctx.frame.image, self._region)
        self._rounds += 1
        if centers:
            self._empty = 0
            self.log.debug(
                "神秘商店第 %d 轮：匹配到 %d 个目标物品", self._rounds, len(centers)
            )
            for center in centers:
                ctx.io.click(center, double=True)
                self._bought += 1
            if self._rounds >= MAX_ROUNDS:
                self._phase = "close"
                return WorkflowStatus.RUNNING
            ctx.timers.wait("shop_round", 0.24)
            return WorkflowStatus.RUNNING

        self._empty += 1
        if self._empty >= VERIFY_CHECKS or self._rounds >= MAX_ROUNDS:
            self._save(ctx.frame.image, "after")
            self.log.info(
                "神秘商店：比对 %d 轮，购买 %d 个，关闭商店",
                self._rounds,
                self._bought,
            )
            self._phase = "close"
            return WorkflowStatus.RUNNING

        self.log.debug(
            "神秘商店第 %d 轮：未匹配到目标物品（%d/%d），稍后复检",
            self._rounds,
            self._empty,
            VERIFY_CHECKS,
        )
        ctx.timers.wait("shop_round", VERIFY_INTERVAL)
        return WorkflowStatus.RUNNING

    def _close(self, ctx: StepContext, now: float) -> WorkflowStatus:
        ctx.io.press("cancel")
        self._cooldown_until = now + 1.5
        self.reset()
        return WorkflowStatus.DONE

    def _dismiss_notice(self, ctx: StepContext, dets: list[TextItem]) -> None:
        """点掉挡在商店前面的公告弹窗，然后继续识别/购买，不能直接关店。"""
        joined = "".join(item.text for item in dets)
        if not any(keyword in joined for keyword in NOTICE_KEYWORDS):
            return
        confirm = next(
            (item for item in dets if item.text.strip() == CONFIRM_LABEL), None
        )
        if confirm is not None:
            ctx.io.click(confirm.center)
        else:
            ctx.io.press("confirm")
        self.log.info("神秘商店提示弹窗挡住操作，已点「确认」，继续购买")

    # ---------- 匹配 ----------

    def find_items(
        self,
        image: np.ndarray,
        region: Optional[tuple[int, int, int, int]] = None,
    ) -> list[Point]:
        search, (offset_x, offset_y) = crop_region(image, region)
        matches: list[Point] = []
        for _name, template in self._templates:
            for x, y in find_matches(search, template, self.settings.match_threshold):
                center = (x + offset_x, y + offset_y)
                if all(
                    abs(center[0] - cx) > template.shape[1] // 2
                    or abs(center[1] - cy) > template.shape[0] // 2
                    for cx, cy in matches
                ):
                    matches.append(center)
        return sorted(matches, key=lambda point: (point[1], point[0]))

    @staticmethod
    def _shop_region(
        dets: list[TextItem], image: np.ndarray
    ) -> Optional[tuple[int, int, int, int]]:
        if image is None or not dets:
            return None
        title = None
        buttons = []
        for item in dets:
            text = item.text.strip()
            if not text:
                continue
            x1, y1, x2, y2 = item.bbox
            if TITLE_KEYWORD in text:
                title = (x1, y1, x2, y2)
            elif any(word in text for word in SHOP_BUTTON_KEYWORDS):
                buttons.append((x1, y1, x2, y2))
        if title is None:
            return None

        tx1, ty1, tx2, ty2 = title
        below = [box for box in buttons if box[1] >= ty2]
        if below:
            left = min([tx1] + [box[0] for box in below])
            right = max([tx2] + [box[2] for box in below])
            bottom = max(box[3] for box in below)
        else:
            center_x = (tx1 + tx2) // 2
            width = max(320, (tx2 - tx1) * 5)
            left = center_x - width // 2
            right = center_x + width // 2
            bottom = ty2 + 180

        height, width = image.shape[:2]
        x0 = max(0, left - 60)
        y0 = max(0, ty1 - 20)
        x1 = min(width, right + 60)
        y1 = min(height, bottom + 20)
        if x1 - x0 < 60 or y1 - y0 < 60:
            return None
        return x0, y0, x1, y1

    # ---------- 输入输出 ----------

    def _ocr(self, ctx: StepContext) -> list[TextItem]:
        ocr = ctx.services.ocr
        if ocr is None or not ocr.is_available():
            return []
        try:
            return list(ocr.read(ctx.frame.image))
        except Exception as error:
            self.log.warning("神秘商店 OCR 失败：%s", error)
            return []

    def _save(self, image, tag: str) -> None:
        if image is None or not self.settings.screenshot_dir:
            return
        try:
            directory = Path(self.settings.screenshot_dir)
            directory.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
            path = directory / f"{stamp}_{tag}.png"
            cv2.imencode(".png", image)[1].tofile(str(path))
            self.log.info("商店截图已保存：%s", path)
        except Exception as error:
            self.log.info("商店截图保存失败：%s", error)
