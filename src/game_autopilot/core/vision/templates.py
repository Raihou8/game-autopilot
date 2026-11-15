from __future__ import annotations

from typing import Optional, Sequence

import cv2
import numpy as np

from ..types import Point


def read_image(path: str) -> Optional[np.ndarray]:
    """读取图片，绕开 cv2.imread 不支持非 ASCII 路径的问题。"""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def match_best(
    image: np.ndarray,
    template: np.ndarray,
    threshold: float,
) -> Optional[tuple[float, Point]]:
    if image is None or template is None or template.size == 0:
        return None
    if template.shape[0] > image.shape[0] or template.shape[1] > image.shape[1]:
        return None
    result = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)
    _min_val, max_val, _min_loc, max_loc = cv2.minMaxLoc(result)
    if not np.isfinite(max_val) or max_val < threshold:
        return None
    height, width = template.shape[:2]
    return float(max_val), (max_loc[0] + width // 2, max_loc[1] + height // 2)


def find_matches(
    image: np.ndarray,
    template: np.ndarray,
    threshold: float,
) -> list[Point]:
    """返回所有不重叠匹配，用于商店的多个格子。"""
    if image is None or template is None or template.size == 0:
        return []
    if template.shape[0] > image.shape[0] or template.shape[1] > image.shape[1]:
        return []
    result = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)
    height, width = template.shape[:2]
    matches: list[Point] = []
    while True:
        _min_val, max_val, _min_loc, max_loc = cv2.minMaxLoc(result)
        if not np.isfinite(max_val) or max_val < threshold:
            break
        x, y = max_loc
        matches.append((x + width // 2, y + height // 2))
        x0 = max(0, x - width // 2)
        y0 = max(0, y - height // 2)
        result[y0 : y0 + height, x0 : x0 + width] = -1
    return matches


def crop_region(
    image: np.ndarray,
    region: Optional[Sequence[int]],
) -> tuple[np.ndarray, tuple[int, int]]:
    if image is None:
        return image, (0, 0)
    if region is None or len(region) != 4:
        return image, (0, 0)
    x0, y0, x1, y1 = (int(value) for value in region)
    x0 = max(0, x0)
    y0 = max(0, y0)
    x1 = min(image.shape[1], x1)
    y1 = min(image.shape[0], y1)
    if x1 <= x0 or y1 <= y0:
        return image, (0, 0)
    return image[y0:y1, x0:x1], (x0, y0)
