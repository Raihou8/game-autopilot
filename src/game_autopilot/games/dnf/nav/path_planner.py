"""白图的路径规划：清完一间后往哪个方向走。"""

from __future__ import annotations

import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class PathPlanner:
    """返回下一个该走的方向（left / right / up / down）。"""

    def next_direction(self, room_index: int, image=None) -> str:
        raise NotImplementedError

    def describe(self) -> str:
        return type(self).__name__


class RightwardPlanner(PathPlanner):
    """一直向右推进。线性地图够用；出口在上/下/左时需要小地图规划器。"""

    def next_direction(self, room_index: int, image=None) -> str:
        return "right"


class MinimapPathPlanner(PathPlanner):
    """朝小地图上的 BOSS 标记推进。

    小地图在右上角，用颜色阈值分别找玩家（青色）和 BOSS（红色），
    在位移更大的轴上朝 BOSS 走。是方向性推进，不是完整寻路；卡住由解卡兜底。
    """

    REGION = (0.900, 0.020, 0.100, 0.090)
    PLAYER_HSV = (((90, 130),), (150, 255), (150, 255))
    BOSS_HSV = (((0, 12), (170, 180)), (120, 255), (120, 255))
    MIN_AREA = 4

    def __init__(self, region=None):
        self.region = tuple(region) if region else self.REGION

    def describe(self) -> str:
        values = ",".join(f"{value:.3f}" for value in self.region)
        return f"MinimapPathPlanner(region=({values}))"

    def next_direction(self, room_index: int, image=None) -> str:
        if image is None:
            return "right"
        player = self._find_blob(image, self.PLAYER_HSV)
        boss = self._find_blob(image, self.BOSS_HSV)
        if player is None or boss is None:
            return "right"
        dx = boss[0] - player[0]
        dy = boss[1] - player[1]
        if abs(dx) >= abs(dy):
            return "right" if dx > 0 else "left"
        return "down" if dy > 0 else "up"

    def _find_blob(self, image, hsv_spec):
        h, w = image.shape[:2]
        rx, ry, rw, rh = self.region
        x0, y0 = int(w * rx), int(h * ry)
        x1, y1 = min(w, int(w * (rx + rw))), min(h, int(h * (ry + rh)))
        if x1 - x0 < 10 or y1 - y0 < 5:
            return None

        minimap = image[y0:y1, x0:x1]
        hsv = cv2.cvtColor(minimap, cv2.COLOR_BGR2HSV)
        mask = self._mask_of(hsv, hsv_spec)

        n, _, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
        if n <= 1:
            return None
        index = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        if stats[index, cv2.CC_STAT_AREA] < self.MIN_AREA:
            return None
        return x0 + int(cents[index][0]), y0 + int(cents[index][1])

    @staticmethod
    def _mask_of(hsv, hsv_spec):
        h_ranges, (s_lo, s_hi), (v_lo, v_hi) = hsv_spec
        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for lo_h, hi_h in h_ranges:
            lower = np.array([lo_h, s_lo, v_lo], dtype=np.uint8)
            upper = np.array([hi_h, s_hi, v_hi], dtype=np.uint8)
            mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lower, upper))
        return mask


PLANNERS = {
    "rightward": RightwardPlanner,
    "minimap": MinimapPathPlanner,
}


def create_path_planner(name: str = "rightward", region=None) -> PathPlanner:
    key = (name or "rightward").lower()
    if key not in PLANNERS:
        raise ValueError(f"未知的路径规划器：{name}，可选：{sorted(PLANNERS)}")
    planner = PLANNERS[key](region=region) if key == "minimap" else PLANNERS[key]()
    logger.info("路径规划器：%s", planner.describe())
    return planner
