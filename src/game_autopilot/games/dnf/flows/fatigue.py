from __future__ import annotations

import logging
import re
from typing import Optional, TYPE_CHECKING

import cv2

from ....core.types import Size
from ....core.vision.ocr import TextItem
from ..config import FatigueSettings

if TYPE_CHECKING:
    from ....core.vision.ocr import OcrEngine


class FatigueReader:
    """从提示确认的同一次 OCR 结果中解析「剩余/上限」疲劳值。"""

    PATTERN = re.compile(r"^\s*(\d{1,3})\s*[/|\\lIoO]\s*(\d{1,4})\s*$")
    DEFAULT_REGION = [0.79, 0.93, 0.13, 0.05]
    # 疲劳数字是白字，二值化后放大重认，斜杠不会被认成数字。
    BINARY_THRESHOLD = 160
    ZOOM_SCALE = 2
    PADDING = 8

    def __init__(self, settings: FatigueSettings, log: logging.Logger):
        self.settings = settings
        self.log = log

    def read(
        self,
        dets: list[TextItem],
        screen: Size,
        image=None,
        ocr: Optional["OcrEngine"] = None,
    ) -> Optional[int]:
        texts = [item.text.strip() for item in dets]
        if any("疲劳不足" in text for text in texts):
            self.log.info("检测到「疲劳不足」弹窗")
            return 0

        x, y, w, h = self.settings.region or self.DEFAULT_REGION
        width, height = screen
        rx1 = max(0, int(x * width))
        ry1 = max(0, int(y * height))
        rx2 = min(width, int((x + w) * width))
        ry2 = min(height, int((y + h) * height))
        if rx2 <= rx1 or ry2 <= ry1:
            return None

        region_items = [
            item
            for item in dets
            if rx1 <= item.center[0] <= rx2 and ry1 <= item.center[1] <= ry2
        ]

        for item in region_items:
            value = self._parse(item.text)
            if value is not None:
                self.log.info("疲劳值：%s", item.text.strip())
                return value

        # 全屏 OCR 常把斜杠认成 7（172/188 → 1727188）。紧裁文本框后
        # 二值化放大重认，能稳定读出 172/188。
        if image is not None and ocr is not None and ocr.is_available():
            for item in region_items:
                if sum(char.isdigit() for char in item.text) < 2:
                    continue
                value = self._read_zoomed(image, item.bbox, ocr, item.text)
                if value is not None:
                    return value
            value = self._read_region(image, (rx1, ry1, rx2, ry2), ocr)
            if value is not None:
                return value

        if region_items:
            self.log.info(
                "未能从 %d 条 OCR 文本中读出疲劳值；疲劳区域文本：%s",
                len(dets),
                [f"{item.text}@{item.center}" for item in region_items],
            )
        elif dets:
            self.log.info(
                "未能从 %d 条 OCR 文本中读出疲劳值（疲劳区域无文本）", len(dets)
            )
        return None

    def _read_zoomed(self, image, bbox, ocr: "OcrEngine", raw: str) -> Optional[int]:
        x1, y1, x2, y2 = bbox
        height, width = image.shape[:2]
        pad = self.PADDING
        crop = image[
            max(0, y1 - pad) : min(height, y2 + pad),
            max(0, x1 - pad) : min(width, x2 + pad),
        ]
        return self._read_binary(crop, ocr, raw)

    def _read_region(self, image, region, ocr: "OcrEngine") -> Optional[int]:
        x1, y1, x2, y2 = region
        # 区域左边界贴着青色疲劳条，往右让约 1% 画面宽度避开它。
        x1 += max(4, image.shape[1] // 100)
        crop = image[y1:y2, x1:x2]
        return self._read_binary(crop, ocr, "疲劳区域")

    def _read_binary(self, crop, ocr: "OcrEngine", raw: str) -> Optional[int]:
        if crop.size == 0:
            return None
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, self.BINARY_THRESHOLD, 255, cv2.THRESH_BINARY)
        zoom = cv2.resize(
            binary, None, fx=self.ZOOM_SCALE, fy=self.ZOOM_SCALE, interpolation=cv2.INTER_CUBIC
        )
        for item in ocr.read(cv2.cvtColor(zoom, cv2.COLOR_GRAY2BGR)):
            value = self._parse(item.text)
            if value is not None:
                self.log.info("疲劳值（放大复核）：%s（全屏原文 %s）", item.text.strip(), raw)
                return value
        return None

    def _parse(self, text: str) -> Optional[int]:
        match = self.PATTERN.match((text or "").strip())
        if not match:
            return None
        remaining = int(match.group(1))
        total = int(match.group(2))
        if remaining > total:
            return None
        return remaining
