from __future__ import annotations

import logging
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

logger = logging.getLogger(__name__)

_DLL_DIR_HANDLES: list = []


def _preload_cuda_dlls() -> bool:
    if not sys.platform.startswith("win"):
        return False
    if _DLL_DIR_HANDLES:
        return True
    try:
        import torch

        lib_dir = Path(torch.__file__).resolve().parent / "lib"
        if not lib_dir.is_dir():
            return False
        _DLL_DIR_HANDLES.append(os.add_dll_directory(str(lib_dir)))
        logger.info("已加入 torch 的 CUDA DLL 目录：%s", lib_dir)
        return True
    except Exception as error:
        logger.debug("CUDA DLL 预加载失败：%s", error)
        return False


@dataclass(frozen=True)
class TextItem:
    text: str
    confidence: float
    bbox: tuple[int, int, int, int]
    center: tuple[int, int]


def label_click_point(text: str, bbox, label: str) -> tuple[int, int] | None:
    """在一张可能合并了多个菜单项的 OCR 框里定位 label 的点击点。

    OCR 会把同一行的相邻文字合并成一个框（例如「团队频道 选择角色 选择频道」）。
    整框中心可能压在别的菜单项上，所以按 label 在整串中的字符比例推算它自己
    那一段的位置。
    """
    text = (text or "").strip()
    if not text or not bbox:
        return None
    index = text.find(label)
    if index < 0:
        return None
    x1, y1, x2, y2 = bbox
    width = x2 - x1
    if width <= 0:
        return None
    ratio = (index + len(label) / 2) / max(len(text), 1)
    return int(x1 + width * ratio), int((y1 + y2) / 2)


class OcrEngine:
    """RapidOCR 轻量封装，兼容 v3 与 v1 API。"""

    def __init__(
        self,
        use_gpu: bool = False,
        det_model_dir: str = "",
        rec_model_dir: str = "",
        cls_model_dir: str = "",
    ):
        self._engine = None
        try:
            from rapidocr import RapidOCR

            self._v3 = True
        except ImportError:
            try:
                from rapidocr_onnxruntime import RapidOCR

                self._v3 = False
            except ImportError:
                logger.warning("未安装 RapidOCR，OCR 已禁用")
                return

        try:
            if use_gpu:
                _preload_cuda_dlls()
            self._engine = self._build(det_model_dir, rec_model_dir, cls_model_dir, use_gpu)
            logger.info("RapidOCR 初始化成功（v%s）", "3" if self._v3 else "1")
        except Exception as error:
            logger.error("RapidOCR 初始化失败：%s", error)
            self._engine = None

    def _build(self, det: str, rec: str, cls: str, use_gpu: bool):
        from rapidocr import RapidOCR as V3

        provided = {k: v for k, v in {"Det": det, "Rec": rec, "Cls": cls}.items() if v}
        if self._v3:
            params: dict[str, object] = {}
            if use_gpu:
                params["EngineConfig.onnxruntime.use_cuda"] = True
            for key, value in provided.items():
                params[f"{key}.model_path"] = value
            return V3(params=params) if params else V3()

        from rapidocr_onnxruntime import RapidOCR as V1

        kwargs: dict[str, object] = {}
        for key, value in provided.items():
            kwargs[f"{key.lower()}_model_path"] = value
        if use_gpu:
            kwargs["use_gpu"] = True
        return V1(**kwargs) if kwargs else V1()

    def is_available(self) -> bool:
        return self._engine is not None

    def read(self, image) -> list[TextItem]:
        if self._engine is None:
            return []
        start = time.perf_counter()
        try:
            raw = self._run(image)
            items = [item for item in (self._to_item(*row) for row in raw) if item is not None]
            logger.debug("OCR 识别 %d 条文本，耗时 %.1fms", len(items), (time.perf_counter() - start) * 1000)
            return items
        except Exception as error:
            logger.error("OCR 识别失败：%s", error)
            return []

    def texts(self, image) -> list[str]:
        return [item.text for item in self.read(image)]

    def find(self, image, keywords: Sequence[str]) -> TextItem | None:
        lowered = [keyword.lower() for keyword in keywords]
        for item in self.read(image):
            text = item.text.lower()
            if any(keyword in text for keyword in lowered):
                return item
        return None

    def _run(self, image) -> list[tuple]:
        if self._v3:
            output = self._engine(image)
            if output is None or getattr(output, "boxes", None) is None:
                return []
            count = len(output.boxes)
            texts = output.txts if getattr(output, "txts", None) is not None else [None] * count
            scores = output.scores if getattr(output, "scores", None) is not None else [0.0] * count
            return list(zip(output.boxes, texts, scores))
        result, _ = self._engine(image)
        return [(row[0], row[1], row[2]) for row in (result or [])]

    @staticmethod
    def _to_item(points, text, confidence) -> TextItem | None:
        if points is None or text is None:
            return None
        xs = [point[0] for point in points]
        ys = [point[1] for point in points]
        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        return TextItem(
            text=str(text),
            confidence=float(confidence),
            bbox=(int(x1), int(y1), int(x2), int(y2)),
            center=((x1 + x2) // 2, (y1 + y2) // 2),
        )
