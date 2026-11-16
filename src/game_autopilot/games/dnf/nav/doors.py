"""白图门导航（生命巡礼/风暴逆鳞）的门/传送圆环检测。

门有两个特征：
1. 竖直亮青色光柱；
2. 地面上的亮青色圆环（更可靠，光柱会被伤害数字/技能特效打断）。

实机 61 帧标注对比：YOLO 的 `door` 类召回 100%（置信度 0.6 仍全中），
而按颜色找光柱的旧实现只有 55.7%，且无标注帧上大量误检。所以默认优先用
模型检测（`doors_from_entities`），颜色检测只作为模型没检出时的兜底。
方向选择由策略层按小地图决定。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# 模型里代表出口门的标签
MODEL_DOOR_LABELS = ("door", "boss_door")


@dataclass
class Door:
    x: int
    y: int
    kind: str = "pillar"
    score: float = 0.0
    ring_width: int = 0
    pillar_box: Optional[Tuple[int, int, int, int]] = None
    ring_box: Optional[Tuple[int, int, int, int]] = None

    @classmethod
    def from_detection(
        cls, bbox: Tuple[int, int, int, int], kind: str, confidence: float
    ) -> "Door":
        """模型框 -> 门。框底边就是光柱落脚的地面，也就是传送圆环所在高度。"""
        x0, y0, x1, y1 = bbox
        return cls(
            x=(x0 + x1) // 2,
            y=y1,
            kind=kind,
            score=confidence,
            ring_width=max(0, x1 - x0),
            pillar_box=(x0, y0, x1 - x0, y1 - y0),
        )


def doors_from_entities(
    entities: Iterable,
    min_confidence: float = 0.5,
    merge_radius: float = 24.0,
    labels: Sequence[str] = MODEL_DOOR_LABELS,
) -> List[Door]:
    """把模型检出的门实体转成 Door，并合并同一扇门的重复框。"""
    doors: List[Door] = []
    wanted = {label.lower() for label in labels}
    for entity in entities:
        if str(getattr(entity, "label", "")).lower() not in wanted:
            continue
        confidence = float(getattr(entity, "confidence", 0.0))
        if confidence < min_confidence:
            continue
        door = Door.from_detection(tuple(entity.bbox), entity.label, confidence)
        for index, existing in enumerate(doors):
            if (
                abs(existing.x - door.x) <= merge_radius
                and abs(existing.y - door.y) <= merge_radius
            ):
                if door.score > existing.score:
                    doors[index] = door
                break
        else:
            doors.append(door)
    doors.sort(key=lambda item: -item.score)
    return doors


class DoorPortalDetector:
    def __init__(
        self,
        stable_frames: int = 4,
        window_frames: int = 8,
        stability_radius: float = 16.0,
        include_ring_only: bool = True,
    ):
        self.stable_frames = max(1, int(stable_frames))
        self.window_frames = max(self.stable_frames, int(window_frames))
        self.stability_radius = float(stability_radius)
        self.include_ring_only = include_ring_only
        self._history: deque = deque(maxlen=self.window_frames)
        self.last_candidates: List[Door] = []

    def reset(self) -> None:
        self._history.clear()
        self.last_candidates = []

    def detect(self, image, stable: bool = True) -> List[Door]:
        if image is None or getattr(image, "size", 0) == 0:
            self.last_candidates = []
            return []
        candidates = self._detect_candidates(image)
        self.last_candidates = candidates
        self._history.append(candidates)
        if not stable or self.stable_frames <= 1:
            return candidates
        return [door for door in candidates if self._is_stable(door)]

    def _is_stable(self, door: Door) -> bool:
        hits = 0
        for frame in self._history:
            if any(self._same_door(door, other) for other in frame):
                hits += 1
        return hits >= self.stable_frames

    def _same_door(self, a: Door, b: Door) -> bool:
        return ((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** 0.5 <= self.stability_radius

    # ---- 候选 ----

    def _detect_candidates(self, image) -> List[Door]:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        doors = self._detect_pillars(hsv)
        if self.include_ring_only:
            doors.extend(self._detect_rings(hsv, doors))
        doors.sort(key=lambda door: -door.score)
        return doors

    def _detect_pillars(self, hsv) -> List[Door]:
        mask = cv2.inRange(
            hsv, np.array([90, 125, 95]), np.array([122, 255, 255])
        )
        mask[0:100, :] = 0
        mask[0:150, 925:] = 0
        mask[505:, :] = 0
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 9))
        )
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 9))
        )
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 9))
        )
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        out = []
        for i in range(1, n):
            x, y, w, h, area = (int(value) for value in stats[i])
            if w < 3 or w > 70 or h < 45 or h / max(w, 1) < 1.8 or area < 120:
                continue
            base_y = y + h
            if base_y < 180:
                continue
            band = hsv[
                max(0, base_y - 14) : min(hsv.shape[0], base_y + 8),
                max(0, x - 30) : min(hsv.shape[1], x + w + 30),
            ]
            if band.size == 0:
                continue
            ring_mask = cv2.inRange(
                band, np.array([85, 120, 140]), np.array([130, 255, 255])
            )
            ring_px = int(ring_mask.sum() // 255)
            ring_cols = np.where(ring_mask.sum(axis=0) > 0)[0]
            ring_w = int(ring_cols.max() - ring_cols.min() + 1) if ring_cols.size else 0
            if ring_px < 40 or ring_w < 22:
                continue
            out.append(
                Door(
                    x=x + w // 2,
                    y=base_y,
                    kind="pillar",
                    score=float(area) * (h / max(w, 1)),
                    ring_width=ring_w,
                    pillar_box=(x, y, w, h),
                )
            )
        return out

    def _detect_rings(self, hsv, pillars: Sequence[Door]) -> List[Door]:
        cyan = cv2.inRange(
            hsv, np.array([80, 90, 140]), np.array([135, 255, 255])
        )
        bright = cv2.inRange(
            hsv, np.array([0, 0, 200]), np.array([180, 55, 255])
        )
        mask = cv2.bitwise_or(cyan, bright)
        mask[0:180, :] = 0
        mask[0:150, 925:] = 0
        mask[520:, :] = 0
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3))
        )
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        )
        n, _, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
        out = []
        for i in range(1, n):
            x, y, w, h, area = (int(value) for value in stats[i])
            if w < 25 or w > 100 or h < 5 or h > 42:
                continue
            if w / max(h, 1) < 1.5 or area < 70:
                continue
            cx, cy = int(cents[i][0]), int(cents[i][1])
            if cx < 20 or cx > 1044:
                continue
            if any(((cx - p.x) ** 2 + (cy - p.y) ** 2) ** 0.5 < 26 for p in pillars):
                continue
            out.append(
                Door(
                    x=cx,
                    y=cy,
                    kind="ring",
                    score=float(area) * (w / max(h, 1)),
                    ring_width=w,
                    ring_box=(x, y, w, h),
                )
            )
        return out


def choose_door(
    doors: Sequence[Door],
    expected_direction: Optional[str],
    player_center: Optional[Tuple[int, int]] = None,
) -> Optional[Door]:
    """按小地图给出的下一间方向选择门。"""
    if not doors:
        return None
    if len(doors) == 1:
        return doors[0]

    # 不硬性只信光柱：有时右侧门只有圆环、左侧却有一根冰晶被误认成光柱。
    # 左/右按最靠边的“宽圆环/光柱”选；上/下按离角色 x 最近的圆环选。
    px = player_center[0] if player_center else None
    if expected_direction in ("up", "down"):
        # 上下门的门在地板中间，不按 y 高低判断；选离角色 x 最近、
        # 圆环更宽的候选。离角色 x 太远的都是左右侧门，不能拿来当上下门。
        floor = [door for door in doors if door.y >= 240] or list(doors)
        near = [
            door for door in floor if px is None or abs(door.x - px) <= 120
        ]
        if px is not None and not near:
            return None
        return min(
            near or floor,
            key=lambda door: (
                abs(door.x - px) if px is not None else 0,
                -door.ring_width,
            ),
        )
    wide = [door for door in doors if door.ring_width >= 30] or list(doors)
    if expected_direction in ("left", "right"):
        # 先看目标方向上有没有带光柱的门（光柱比地面亮带可靠）。
        side_pillars = []
        if px is not None:
            if expected_direction == "left":
                side_pillars = [
                    door for door in doors if door.kind == "pillar" and door.x < px
                ]
            else:
                side_pillars = [
                    door for door in doors if door.kind == "pillar" and door.x > px
                ]
        pool = side_pillars or wide
        if expected_direction == "left":
            return min(pool, key=lambda door: door.x)
        return max(pool, key=lambda door: door.x)

    if px is not None:
        return min(doors, key=lambda door: abs(door.x - px))
    return doors[0]
