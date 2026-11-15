"""白图门导航（生命巡礼/风暴逆鳞）右上角小地图解析。

小地图是固定 6×4 网格（1064x600 面板内约 x=1+18k, y=40+18k）：
- 玩家箭头/红色 BOSS 吸附到最近的网格点；
- 只连接相邻网格房间（上下左右），绝不产生斜线；
- 房间是否已探索用绿色填充比例判断（玩家/BOSS 所在格强制保留）。

输出下一间该往哪个方向走。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass
class MinimapState:
    panel: Tuple[int, int, int, int] = (0, 0, 0, 0)
    player: Optional[Tuple[int, int]] = None
    boss: Optional[Tuple[int, int]] = None
    player_cell: Optional[Tuple[int, int]] = None
    boss_cell: Optional[Tuple[int, int]] = None
    next_direction: Optional[str] = None
    rooms: List[Tuple[int, int]] = field(default_factory=list)
    edges: List[Tuple[Tuple[int, int], Tuple[int, int]]] = field(default_factory=list)
    path: List[Tuple[int, int]] = field(default_factory=list)
    reason: str = ""

    @property
    def valid(self) -> bool:
        return self.player is not None


class MinimapParser:
    # (x, y, w, h) 比例；1064x600 下约 (955,22,106,98)
    DEFAULT_REGION = (955 / 1064, 22 / 600, 106 / 1064, 98 / 600)

    # 面板内固定网格（1064x600 校准）
    GRID_X0 = 1
    GRID_Y0 = 40
    GRID_PITCH = 18
    GRID_COLS = 6
    GRID_ROWS = 4
    CELL_HALF = 6

    def __init__(self, region: Optional[Sequence[float]] = None, **_ignored):
        self.region = tuple(region) if region else self.DEFAULT_REGION
        self._last_state = MinimapState()

    def parse(
        self, image, previous_direction: Optional[str] = None
    ) -> MinimapState:
        self._last_state = MinimapState()
        if image is None or getattr(image, "size", 0) == 0:
            self._last_state.reason = "无图像"
            return self._last_state

        panel_rect = self._panel_rect(image)
        x, y, w, h = panel_rect
        panel = image[y : y + h, x : x + w]
        if panel.size == 0:
            self._last_state.reason = "小地图区域为空"
            return self._last_state

        hsv = cv2.cvtColor(panel, cv2.COLOR_BGR2HSV)
        hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        green = (hue >= 28) & (hue <= 90) & (sat >= 60) & (val >= 50)
        yellow = (hue >= 15) & (hue < 40) & (sat >= 90) & (val >= 70)
        walkable = cv2.bitwise_or(
            green.astype(np.uint8), yellow.astype(np.uint8)
        )
        walkable = cv2.morphologyEx(
            walkable, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8)
        )

        player = self._find_player(hsv, green, w, h)
        boss = self._find_boss(hsv)

        state = MinimapState(panel=panel_rect, player=player, boss=boss)
        if player is None:
            state.reason = "找不到玩家标记"
            self._last_state = state
            return state

        player_cell = self._nearest_grid(player)
        boss_cell = self._nearest_grid(boss) if boss else None
        rooms = self._grid_rooms(green, player_cell, boss_cell)
        state.player_cell = player_cell
        state.boss_cell = boss_cell
        state.rooms = rooms

        boss_direction = self._boss_direction(player, boss)
        if boss is None:
            state.reason = "找不到 BOSS 标记"
            state.next_direction = None
            self._last_state = state
            return state

        graph_direction = None
        if player_cell is not None and boss_cell is not None:
            edges = self._build_edges(rooms, walkable)
            state.edges = [
                (rooms[i], rooms[j])
                for i, neighbors in edges.items()
                for j in neighbors
                if i < j
            ]
            index = {cell: i for i, cell in enumerate(rooms)}
            start = index.get(player_cell)
            goal = index.get(boss_cell)
            if start is not None and goal is not None:
                path = self._bfs(edges, start, goal)
                state.path = [rooms[i] for i in path]
                if len(state.path) >= 2:
                    graph_direction = self._direction(
                        state.path[0], state.path[1]
                    )

        # 图方向只在与 BOSS 方位不冲突时采用；否则用 BOSS 方位。
        if (
            graph_direction
            and boss_direction
            and self._consistent(graph_direction, player, boss)
        ):
            direction = graph_direction
        else:
            direction = boss_direction or graph_direction

        state.next_direction = direction or previous_direction
        state.reason = "ok" if direction else "无可用路线"
        self._last_state = state
        return state

    # ---- 面板/标记 ----

    def _panel_rect(self, image) -> Tuple[int, int, int, int]:
        img_h, img_w = image.shape[:2]
        rx, ry, rw, rh = self.region
        x = max(0, int(round(rx * img_w)))
        y = max(0, int(round(ry * img_h)))
        w = max(1, int(round(rw * img_w)))
        h = max(1, int(round(rh * img_h)))
        return x, y, min(w, img_w - x), min(h, img_h - y)

    def _find_player(self, hsv, green, w: int, h: int):
        mask = cv2.inRange(
            hsv, np.array([85, 140, 140]), np.array([130, 255, 255])
        )
        n, _, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
        candidates = []
        green_near = cv2.dilate(
            green.astype(np.uint8), np.ones((5, 5), np.uint8)
        )
        for i in range(1, n):
            x, y, cw, ch, area = stats[i]
            if not (8 <= area <= 120 and 2 <= cw <= 12 and 3 <= ch <= 14):
                continue
            cx, cy = int(cents[i][0]), int(cents[i][1])
            edge = cx <= 2 or cy <= 2 or cx >= w - 3 or cy >= h - 3
            near_green = bool(
                green_near[min(h - 1, max(0, cy)), min(w - 1, max(0, cx))]
            )
            score = area + (30 if near_green else 0) - (40 if edge else 0)
            score -= abs(cw - 4) + abs(ch - 5)
            candidates.append((score, cx, cy))
        if not candidates:
            return None
        candidates.sort(reverse=True)
        return candidates[0][1], candidates[0][2]

    def _find_boss(self, hsv):
        mask = cv2.inRange(
            hsv, np.array([0, 140, 70]), np.array([12, 255, 255])
        ) | cv2.inRange(
            hsv, np.array([168, 140, 70]), np.array([180, 255, 255])
        )
        n, _, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
        best = None
        for i in range(1, n):
            area = int(stats[i, 4])
            if area < 15:
                continue
            cx, cy = int(cents[i][0]), int(cents[i][1])
            if best is None or area > best[0]:
                best = (area, cx, cy)
        return (best[1], best[2]) if best else None

    # ---- 固定网格 ----

    def _nearest_grid(self, point, max_distance: float = 14.0):
        if point is None:
            return None
        col = int(round((point[0] - self.GRID_X0) / self.GRID_PITCH))
        row = int(round((point[1] - self.GRID_Y0) / self.GRID_PITCH))
        if not (0 <= col < self.GRID_COLS and 0 <= row < self.GRID_ROWS):
            return None
        cell = (
            self.GRID_X0 + col * self.GRID_PITCH,
            self.GRID_Y0 + row * self.GRID_PITCH,
        )
        if self._distance(point, cell) > max_distance:
            return None
        return cell

    def _cell_green_fraction(self, green, cell) -> float:
        cx, cy = cell
        half = self.CELL_HALF
        h, w = green.shape[:2]
        x0, x1 = max(0, cx - half), min(w, cx + half + 1)
        y0, y1 = max(0, cy - half), min(h, cy + half + 1)
        if x1 <= x0 or y1 <= y0:
            return 0.0
        region = green[y0:y1, x0:x1]
        return float(region.mean()) if region.size else 0.0

    def _grid_rooms(self, green, player_cell, boss_cell):
        rooms = []
        for row in range(self.GRID_ROWS):
            for col in range(self.GRID_COLS):
                cell = (
                    self.GRID_X0 + col * self.GRID_PITCH,
                    self.GRID_Y0 + row * self.GRID_PITCH,
                )
                if self._cell_green_fraction(green, cell) >= 0.25:
                    rooms.append(cell)
        for cell in (player_cell, boss_cell):
            if cell is not None and cell not in rooms:
                rooms.append(cell)
        return rooms

    def _build_edges(self, rooms, walkable):
        index = {cell: i for i, cell in enumerate(rooms)}
        room_set = set(rooms)
        edges = {i: [] for i in range(len(rooms))}
        for cell in rooms:
            i = index[cell]
            right = (cell[0] + self.GRID_PITCH, cell[1])
            down = (cell[0], cell[1] + self.GRID_PITCH)
            for neighbor in (right, down):
                if neighbor not in room_set:
                    continue
                if not self._gap_connected(walkable, cell, neighbor):
                    continue
                j = index[neighbor]
                edges[i].append(j)
                edges[j].append(i)
        return edges

    @staticmethod
    def _gap_connected(walkable, a, b) -> bool:
        """相邻网格房间之间是否有绿色/黄色连接线。"""
        mx = (a[0] + b[0]) // 2
        my = (a[1] + b[1]) // 2
        h, w = walkable.shape[:2]
        x0, x1 = max(0, mx - 2), min(w, mx + 3)
        y0, y1 = max(0, my - 2), min(h, my + 3)
        return bool(walkable[y0:y1, x0:x1].any())

    @staticmethod
    def _bfs(edges, start: int, goal: int):
        if start == goal:
            return [start]
        queue = deque([start])
        prev = {start: None}
        while queue:
            node = queue.popleft()
            for nxt in edges.get(node, ()):
                if nxt in prev:
                    continue
                prev[nxt] = node
                if nxt == goal:
                    path = [goal]
                    while path[-1] != start:
                        path.append(prev[path[-1]])
                    return list(reversed(path))
                queue.append(nxt)
        return []

    # ---- 方向 ----

    @staticmethod
    def _direction(a, b) -> Optional[str]:
        dx = b[0] - a[0]
        dy = b[1] - a[1]
        if abs(dx) >= abs(dy):
            return "right" if dx > 0 else "left"
        return "down" if dy > 0 else "up"

    @staticmethod
    def _consistent(direction: str, player, boss) -> bool:
        dx = boss[0] - player[0]
        dy = boss[1] - player[1]
        if dx == 0 and dy == 0:
            return True
        vx = 1 if direction == "right" else -1 if direction == "left" else 0
        vy = 1 if direction == "down" else -1 if direction == "up" else 0
        return vx * dx + vy * dy >= 0

    @staticmethod
    def _boss_direction(player, boss) -> Optional[str]:
        if player is None or boss is None:
            return None
        return MinimapParser._direction(player, boss)

    @staticmethod
    def _distance(a, b) -> float:
        return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5
