from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from ..config import ModelSettings
from .base import DetectionResult, RawDetection

logger = logging.getLogger(__name__)


class ONNXDetector:
    def __init__(self, settings: ModelSettings, cpu_threads: int = 0):
        try:
            import onnxruntime as ort
        except ImportError as error:
            raise RuntimeError(
                "detection.backend=onnxruntime 需要安装 onnxruntime"
            ) from error

        self.model_path = Path(settings.path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"找不到 ONNX 模型：{settings.path}")

        options = ort.SessionOptions()
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if cpu_threads:
            options.intra_op_num_threads = cpu_threads
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")

        self.session = ort.InferenceSession(
            str(self.model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.input = self.session.get_inputs()[0]
        self.input_name = self.input.name
        self.input_size = self._resolve_input_size(self.input.shape, settings.imgsz)
        self.conf_threshold = settings.conf_threshold
        self.iou_threshold = settings.iou_threshold
        self.classes = set(settings.classes) if settings.classes is not None else None
        self.max_det = settings.max_det
        self.class_names = self._resolve_class_names(settings.class_names)
        logger.info(
            "已加载 ONNX 模型 %s（输入=%d，线程=%s）",
            self.model_path,
            self.input_size,
            cpu_threads or "自动",
        )

    def _resolve_input_size(self, shape: Sequence, configured: int | None) -> int:
        height, width = shape[2], shape[3]
        if not isinstance(height, int) or not isinstance(width, int):
            if configured is None:
                raise ValueError("ONNX 输入尺寸不固定，需要在模型配置里设置 imgsz")
            return configured
        if height != width:
            raise ValueError(f"只支持正方形 ONNX 输入：{width}x{height}")
        if configured is not None and configured != height:
            raise ValueError(f"配置的 imgsz {configured} 与 ONNX 输入 {height} 不一致")
        return int(height)

    def _resolve_class_names(self, configured: Sequence[str] | None) -> dict[int, str]:
        names = configured
        if names is None:
            sidecar = self.model_path.with_suffix(".json")
            if sidecar.is_file():
                metadata = json.loads(sidecar.read_text(encoding="utf-8"))
                names = metadata.get("class_names")
        if isinstance(names, dict):
            return {int(key): str(value) for key, value in names.items()}
        if isinstance(names, (list, tuple)):
            return {index: str(name) for index, name in enumerate(names)}
        raise ValueError("ONNX 模型需要在配置或 JSON 侧车文件里提供 class_names")

    def _preprocess(self, image: np.ndarray):
        height, width = image.shape[:2]
        scale = min(self.input_size / width, self.input_size / height)
        resized_width = max(1, int(round(width * scale)))
        resized_height = max(1, int(round(height * scale)))
        resized = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
        pad_x = (self.input_size - resized_width) // 2
        pad_y = (self.input_size - resized_height) // 2
        letterboxed = np.full((self.input_size, self.input_size, 3), 114, dtype=np.uint8)
        letterboxed[pad_y : pad_y + resized_height, pad_x : pad_x + resized_width] = resized
        tensor = np.ascontiguousarray(
            letterboxed[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32
        )
        return tensor[None] / 255.0, scale, pad_x, pad_y

    @staticmethod
    def _nms(
        boxes: list[list[float]],
        scores: list[float],
        iou_threshold: float,
        max_det: int,
    ) -> list[int]:
        order = np.argsort(np.asarray(scores))[::-1]
        keep: list[int] = []
        array = np.asarray(boxes, dtype=np.float32)
        while len(order) and len(keep) < max_det:
            current = int(order[0])
            keep.append(current)
            if len(order) == 1:
                break
            remaining = order[1:]
            x1 = np.maximum(array[current, 0], array[remaining, 0])
            y1 = np.maximum(array[current, 1], array[remaining, 1])
            x2 = np.minimum(array[current, 2], array[remaining, 2])
            y2 = np.minimum(array[current, 3], array[remaining, 3])
            intersection = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
            area_current = (array[current, 2] - array[current, 0]) * (
                array[current, 3] - array[current, 1]
            )
            area_remaining = (array[remaining, 2] - array[remaining, 0]) * (
                array[remaining, 3] - array[remaining, 1]
            )
            union = area_current + area_remaining - intersection
            ious = np.divide(
                intersection, union, out=np.zeros_like(intersection), where=union > 0
            )
            order = remaining[ious <= iou_threshold]
        return keep

    def _decode(self, output, original_shape, scale, pad_x, pad_y) -> list[RawDetection]:
        predictions = np.asarray(output)
        if predictions.ndim == 3:
            if predictions.shape[0] != 1:
                raise ValueError("只支持单批次（batch=1）的 ONNX 输出")
            predictions = predictions[0]
        if predictions.ndim != 2:
            raise ValueError(f"不支持的 ONNX 输出形状：{predictions.shape}")
        if predictions.shape[0] < predictions.shape[1]:
            predictions = predictions.T
        if predictions.shape[1] < 5:
            raise ValueError("YOLO 原始输出必须包含 xywh 和类别分数")

        boxes_by_class: dict[int, list[list[float]]] = {}
        scores_by_class: dict[int, list[float]] = {}
        image_height, image_width = original_shape
        for row in predictions:
            if not np.all(np.isfinite(row)):
                continue
            class_id = int(np.argmax(row[4:]))
            confidence = float(row[4 + class_id])
            if confidence < self.conf_threshold:
                continue
            if self.classes is not None and class_id not in self.classes:
                continue
            center_x, center_y, width, height = row[:4]
            x1 = (center_x - width / 2 - pad_x) / scale
            y1 = (center_y - height / 2 - pad_y) / scale
            x2 = (center_x + width / 2 - pad_x) / scale
            y2 = (center_y + height / 2 - pad_y) / scale
            x1, x2 = np.clip((x1, x2), 0, image_width)
            y1, y2 = np.clip((y1, y2), 0, image_height)
            if x2 <= x1 or y2 <= y1:
                continue
            boxes_by_class.setdefault(class_id, []).append(
                [float(x1), float(y1), float(x2), float(y2)]
            )
            scores_by_class.setdefault(class_id, []).append(confidence)

        detections: list[RawDetection] = []
        for class_id, boxes in boxes_by_class.items():
            for index in self._nms(
                boxes, scores_by_class[class_id], self.iou_threshold, self.max_det
            ):
                x1, y1, x2, y2 = boxes[index]
                detections.append(
                    RawDetection(
                        class_id=class_id,
                        class_name=self.class_names.get(class_id, f"class_{class_id}"),
                        confidence=scores_by_class[class_id][index],
                        bbox=(int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))),
                    )
                )
        return sorted(detections, key=lambda item: item.confidence, reverse=True)[: self.max_det]

    def predict(self, image: np.ndarray) -> DetectionResult:
        start = time.perf_counter()
        tensor, scale, pad_x, pad_y = self._preprocess(image)
        outputs = self.session.run(None, {self.input_name: tensor})
        if len(outputs) != 1:
            raise ValueError(f"期望 1 个 YOLO 原始输出，实际得到 {len(outputs)} 个")
        detections = self._decode(outputs[0], image.shape[:2], scale, pad_x, pad_y)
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
        self.session = None


class ONNXMultiModelDetector:
    def __init__(self, model_configs: dict[str, ModelSettings], cpu_threads: int = 0):
        self.detectors = {
            name: ONNXDetector(settings=settings, cpu_threads=cpu_threads)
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
