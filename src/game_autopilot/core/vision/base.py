from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from ..config import ModelSettings
from ..types import BBox, Point, Size


@dataclass(frozen=True)
class RawDetection:
    class_id: int
    class_name: str
    confidence: float
    bbox: BBox

    @property
    def center(self) -> Point:
        x1, y1, x2, y2 = self.bbox
        return (x1 + x2) // 2, (y1 + y2) // 2

    @property
    def size(self) -> Size:
        x1, y1, x2, y2 = self.bbox
        return x2 - x1, y2 - y1

    @property
    def width(self) -> int:
        return self.size[0]

    @property
    def height(self) -> int:
        return self.size[1]

    @property
    def area(self) -> int:
        return self.width * self.height


@dataclass
class DetectionResult:
    detections: list[RawDetection] = field(default_factory=list)
    inference_time: float = 0.0


class Detector(Protocol):
    def predict(self, image: np.ndarray) -> DetectionResult: ...
    def get_class_names(self) -> dict[int, str]: ...
    def warmup(self, image_size: tuple[int, int] = (640, 480)) -> float: ...
    def close(self) -> None: ...


def run_detection(detector: Detector, image: np.ndarray) -> dict[str, DetectionResult]:
    """把单模型/多模型检测器统一成按模型名分组的结果。"""
    detect_all = getattr(detector, "detect_all", None)
    if callable(detect_all):
        return detect_all(image)
    return {"main": detector.predict(image)}


def create_detector(
    model_configs: dict[str, ModelSettings],
    device: str = "cpu",
    backend: str = "ultralytics",
    cpu_threads: int = 0,
):
    if not model_configs:
        return None
    backend = backend.lower()
    if backend == "ultralytics":
        from .ultralytics import MultiModelDetector, YOLODetector

        if len(model_configs) == 1:
            _, settings = next(iter(model_configs.items()))
            return YOLODetector(settings=settings, device=device)
        return MultiModelDetector(model_configs=model_configs, device=device)
    if backend == "onnxruntime":
        from .onnx import ONNXDetector, ONNXMultiModelDetector

        if device != "cpu":
            raise ValueError("backend='onnxruntime' 要求 device='cpu'")
        if len(model_configs) == 1:
            _, settings = next(iter(model_configs.items()))
            return ONNXDetector(settings=settings, cpu_threads=cpu_threads)
        return ONNXMultiModelDetector(model_configs=model_configs, cpu_threads=cpu_threads)
    raise ValueError(f"不支持的检测后端：{backend}")
