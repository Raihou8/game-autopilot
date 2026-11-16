"""白图的路径规划：清完一间后往哪个方向走。"""

from __future__ import annotations

import logging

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

    直接复用 MinimapParser（动态定位窗口 + 绿色通道像素 BFS），
    避免再维护一套写死区域的颜色阈值。
    """

    def __init__(self, region=None):
        from .minimap import MinimapParser

        self._parser = MinimapParser(region=region)

    def describe(self) -> str:
        values = ",".join(f"{value:.3f}" for value in self._parser.region)
        return f"MinimapPathPlanner(region=({values}))"

    def next_direction(self, room_index: int, image=None) -> str:
        if image is None:
            return "right"
        state = self._parser.parse(image)
        return state.next_direction or "right"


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
