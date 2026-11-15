from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np

from ..config import ModelSettings
from .base import DetectionResult, RawDetection

logger = logging.getLogger(__name__)


class YOLODetector:
    def __init__(self, settings: ModelSettings, device: str = "cpu"):
        from ultralytics import YOLO

        model_path = Path(settings.path)
        if not model_path.exists():
            raise FileNotFoundError(f"找不到模型文件：{settings.path}")
        logger.info("加载 YOLO 模型：%s", model_path)
        self.model = YOLO(str(model_path))
        self.class_names: dict[int, str] = dict(self.model.names)
        self.device = device
        self.conf_threshold = settings.conf_threshold
        self.iou_threshold = settings.iou_threshold
        self.classes = settings.classes
        if str(device).lower().startswith("cuda"):
            try:
                import torch

                if not torch.cuda.is_available():
                    logger.warning("CUDA 不可用，改用 CPU")
                    self.device = "cpu"
            except ImportError:
                logger.warning("未安装 torch，改用 CPU")
                self.device = "cpu"

    def predict(self, image: np.ndarray) -> DetectionResult:
        start = time.perf_counter()
        results = self.model.predict(
            source=image,
            device=self.device,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            classes=self.classes,
            verbose=False,
        )
        detections: list[RawDetection] = []
        if results:
            for box in results[0].boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                class_id = int(box.cls[0].cpu().numpy())
                detections.append(
                    RawDetection(
                        class_id=class_id,
                        class_name=self.class_names.get(class_id, f"class_{class_id}"),
                        confidence=float(box.conf[0].cpu().numpy()),
                        bbox=(int(x1), int(y1), int(x2), int(y2)),
                    )
                )
        return DetectionResult(
            detections=detections, inference_time=time.perf_counter() - start
        )

    def get_class_names(self) -> dict[int, str]:
        return self.class_names

    def warmup(self, image_size: tuple[int, int] = (640, 480)) -> float:
        dummy = np.zeros((image_size[1], image_size[0], 3), dtype=np.uint8)
        start = time.perf_counter()
        self.predict(dummy)
        return time.perf_counter() - start

    def close(self) -> None:
        self.model = None


class MultiModelDetector:
    def __init__(self, model_configs: dict[str, ModelSettings], device: str = "cpu"):
        self.detectors = {
            name: YOLODetector(settings=settings, device=device)
            for name, settings in model_configs.items()
        }

    def detect_all(self, image: np.ndarray) -> dict[str, DetectionResult]:
        return {name: detector.predict(image) for name, detector in self.detectors.items()}

    def predict(self, image: np.ndarray) -> DetectionResult:
        merged: list[RawDetection] = []
        elapsed = 0.0
        for result in self.detect_all(image).values():
            merged.extend(result.detections)
            elapsed += result.inference_time
        return DetectionResult(detections=merged, inference_time=elapsed)

    def get_class_names(self) -> dict[int, str]:
        names: dict[int, str] = {}
        for detector in self.detectors.values():
            names.update(detector.get_class_names())
        return names

    def warmup_all(self, image_size: tuple[int, int] = (640, 480)) -> None:
        for detector in self.detectors.values():
            detector.warmup(image_size)

    def warmup(self, image_size: tuple[int, int] = (640, 480)) -> float:
        start = time.perf_counter()
        self.warmup_all(image_size)
        return time.perf_counter() - start

    def close(self) -> None:
        for detector in self.detectors.values():
            detector.close()
