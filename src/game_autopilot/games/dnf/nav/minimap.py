"""白图门导航（生命巡礼/风暴逆鳞）右上角小地图解析。

实机帧校准结论：
- 小地图窗口锚定在屏幕右上角，**窗口大小随地图形状变化**，
  写死的固定区域（旧版 1064x600 下的 955,22,106,98）会切掉玩家标记和房间；
- 蓝色箭头 = 当前角色所在房间；
- 闪烁的问号 = 下一个要进入的房间（问号图标用模板匹配，按形状识别，
  颜色阈值区分不开问号和房间填充）；
- 红色牛头 = BOSS 房间。

输出：问号房间相对角色房间的方向（left/right/up/down，按位移更大的轴取），
问号找不到（闪烁的暗帧）时退回“朝 BOSS 房间”的方向。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

# 问号模板：data/ui_templates 下的 18x18 实机截图
DEFAULT_QUESTION_TEMPLATE = "data/ui_templates/minimap_question.png"
# 模板匹配：UI 图标像素尺寸固定，只在 1.0 附近做少量缩放
QUESTION_SCALES = (0.9, 1.0, 1.1, 1.2, 1.3)
QUESTION_THRESHOLD = 0.75
QUESTION_MIN_CONFIDENCE = 0.8


@dataclass
class MinimapState:
    panel: Tuple[int, int, int, int] = (0, 0, 0, 0)
    player: Optional[Tuple[int, int]] = None
    question: Optional[Tuple[int, int]] = None
    boss: Optional[Tuple[int, int]] = None
    player_cell: Optional[Tuple[int, int]] = None
    boss_cell: Optional[Tuple[int, int]] = None
    next_direction: Optional[str] = None
    content: Optional[Tuple[int, int, int, int]] = None
    rooms: List[Tuple[int, int]] = field(default_factory=list)
    edges: List[Tuple[Tuple[int, int], Tuple[int, int]]] = field(default_factory=list)
    path: List[Tuple[int, int]] = field(default_factory=list)
    question_score: float = 0.0
    reason: str = ""

    @property
    def valid(self) -> bool:
        return self.player is not None

    @property
    def content_found(self) -> bool:
        return self.content is not None


class MinimapParser:
    # 右上角搜索区（按屏幕比例）：覆盖窗口最大时的范围。
    # 下边界 175px 以内即可，再往下是游戏场景（冰阶/草丛），会把绿色内容带脏。
    DEFAULT_REGION = (860 / 1064, 8 / 600, 204 / 1064, 167 / 600)

    # 房间/通道：亮绿色
    GREEN_LOW = (35, 110, 40)
    GREEN_HIGH = (70, 255, 255)
    MIN_CONTENT_AREA = 12

    # 角色箭头：4x6 左右的蓝色小块。箭头会闪烁（暗帧 V 只有 90 左右），
    # 也有偏白的亮色态，所以用两段掩码取并集。
    PLAYER_LOW = (85, 130, 80)
    PLAYER_HIGH = (115, 255, 255)
    PLAYER_PALE_LOW = (85, 40, 140)
    PLAYER_PALE_HIGH = (115, 130, 255)
    PLAYER_MIN_AREA = 4
    PLAYER_MAX_AREA = 80
    PLAYER_MAX_SIZE = (14, 16)

    # BOSS 牛头：8x8 左右的红色小块（常被切成几块，先膨胀再找）
    BOSS_LOW = (0, 145, 85)
    BOSS_HIGH = (10, 255, 255)
    BOSS_LOW2 = (170, 145, 85)
    BOSS_HIGH2 = (180, 255, 255)
    BOSS_MIN_AREA = 15
    BOSS_MAX_AREA = 600
    BOSS_MAX_SIZE = (24, 24)
    BOSS_DILATE = 3

    # 标记离小地图内容的最大距离
    MARKER_MARGIN = 26
    # 问号与角色重合（已经在问号房间里）时的判定半径。
    # 实测房间格距 20~26px，取半格偏大一点：原来 6.0 太小，
    # 角色在格内走 1/4 格就会误判成"已经到问号房间"，方向随即丢失。
    SAME_CELL_RADIUS = 13.0

    # 房间块宽度范围。实测（1067x600）房间块宽 17~26px、连接通道 ≤6px，
    # 阈值取中间值把两者分开，避免整条走廊被算成一个房间。
    ROOM_MIN_WIDTH = 10
    ROOM_MAX_WIDTH = 60

    def __init__(
        self,
        region: Optional[Sequence[float]] = None,
        question_template: Optional[str] = DEFAULT_QUESTION_TEMPLATE,
        question_threshold: float = QUESTION_THRESHOLD,
        **_ignored,
    ):
        self.region = tuple(region) if region else self.DEFAULT_REGION
        self.question_threshold = float(question_threshold)
        self._question_template = self._load_template(question_template)
        self._last_state = MinimapState()

    @staticmethod
    def _load_template(path: Optional[str]):
        if not path:
            return None
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        return image if image is not None and image.size else None

    def content_rect(self, image) -> Optional[Tuple[int, int, int, int]]:
        """当前帧小地图面板内容的屏幕坐标（找不到返回 None）。

        供感知层精确剔除小地图里的图标，避免把整块搜索区都当成禁区。
        """
        if image is None or getattr(image, "size", 0) == 0:
            return None
        x, y, w, h = self._panel_rect(image)
        panel = image[y : y + h, x : x + w]
        if panel.size == 0:
            return None
        content = self._content_box(self._green_mask(cv2.cvtColor(panel, cv2.COLOR_BGR2HSV)))
        if content is None:
            return None
        x0, y0, x1, y1 = content
        return x + x0, y + y0, x1 - x0, y1 - y0

    def parse(
        self, image, previous_direction: Optional[str] = None
    ) -> MinimapState:
        state = MinimapState()
        self._last_state = state
        if image is None or getattr(image, "size", 0) == 0:
            state.reason = "无图像"
            return state

        x, y, w, h = self._panel_rect(image)
        state.panel = (x, y, w, h)
        panel = image[y : y + h, x : x + w]
        if panel.size == 0:
            state.reason = "小地图区域为空"
            return state

        hsv = cv2.cvtColor(panel, cv2.COLOR_BGR2HSV)
        green = self._green_mask(hsv)
        content = self._content_box(green)
        state.content = content
        if content is None:
            state.reason = "小地图无房间内容"
            return state

        center = (
            (content[0] + content[2]) / 2.0,
            (content[1] + content[3]) / 2.0,
        )
        margin = self._content_span(content) + self.MARKER_MARGIN

        player = self._find_player(hsv, center, margin)
        boss = self._find_boss(hsv, center, margin)
        question, score = self._find_question(panel, content)
        state.question_score = score

        if player is not None:
            state.player = (x + player[0], y + player[1])
            state.player_cell = state.player
        if boss is not None:
            state.boss = (x + boss[0], y + boss[1])
            state.boss_cell = state.boss
        if question is not None:
            state.question = (x + question[0], y + question[1])
        # 房间质心同样要加面板偏移：player/question/boss 都是屏幕坐标，
        # 如果 rooms 留下面板局部坐标，特征里相减得到的是面板在屏幕上的位置，
        # 房间相对信息会被完全淹没。
        state.rooms = [(x + cx, y + cy) for cx, cy in self._room_centers(green)]

        if player is None:
            state.reason = "找不到角色标记"
            return state

        direction = None
        if question is not None:
            distance = self._distance(player, question)
            if distance > self.SAME_CELL_RADIUS:
                direction = self._direction(player, question)
                state.reason = "问号房间"
        if direction is None and boss is not None:
            direction = self._direction(player, boss)
            state.reason = (
                "问号在角色房间/未找到，按 BOSS 房间"
                if question is None
                else "问号与角色同格，按 BOSS 房间"
            )
        if direction is None:
            state.reason = "问号和 BOSS 都不可用"
        state.next_direction = direction or previous_direction
        return state

    # ---- 面板与标记 ----

    def _panel_rect(self, image) -> Tuple[int, int, int, int]:
        img_h, img_w = image.shape[:2]
        rx, ry, rw, rh = self.region
        x = max(0, int(round(rx * img_w)))
        y = max(0, int(round(ry * img_h)))
        w = max(1, int(round(rw * img_w)))
        h = max(1, int(round(rh * img_h)))
        return x, y, min(w, img_w - x), min(h, img_h - y)

    def _green_mask(self, hsv):
        return cv2.inRange(
            hsv, np.array(self.GREEN_LOW), np.array(self.GREEN_HIGH)
        ).astype(bool)

    def _content_box(self, green) -> Optional[Tuple[int, int, int, int]]:
        """绿色房间/通道的外接框（用面积过滤掉噪点）。"""
        count, _, stats, _ = cv2.connectedComponentsWithStats(
            green.astype(np.uint8), 8
        )
        x0 = y0 = 10**6
        x1 = y1 = -1
        for index in range(1, count):
            x, y, w, h, area = (int(value) for value in stats[index])
            if area < self.MIN_CONTENT_AREA:
                continue
            x0, y0 = min(x0, x), min(y0, y)
            x1, y1 = max(x1, x + w), max(y1, y + h)
        if x1 < 0:
            return None
        return x0, y0, x1, y1

    @staticmethod
    def _content_span(box: Tuple[int, int, int, int]) -> float:
        x0, y0, x1, y1 = box
        return max(x1 - x0, y1 - y0) / 2.0 + 4.0

    def _find_player(self, hsv, center, max_distance):
        mask = cv2.inRange(
            hsv, np.array(self.PLAYER_LOW), np.array(self.PLAYER_HIGH)
        ) | cv2.inRange(
            hsv, np.array(self.PLAYER_PALE_LOW), np.array(self.PLAYER_PALE_HIGH)
        )
        return self._pick_marker(
            mask,
            center,
            max_distance,
            self.PLAYER_MIN_AREA,
            self.PLAYER_MAX_AREA,
            self.PLAYER_MAX_SIZE,
        )

    def _find_boss(self, hsv, center, max_distance):
        mask = cv2.inRange(
            hsv, np.array(self.BOSS_LOW), np.array(self.BOSS_HIGH)
        ) | cv2.inRange(hsv, np.array(self.BOSS_LOW2), np.array(self.BOSS_HIGH2))
        mask = cv2.dilate(
            mask, np.ones((self.BOSS_DILATE, self.BOSS_DILATE), np.uint8)
        )
        return self._pick_marker(
            mask,
            center,
            max_distance,
            self.BOSS_MIN_AREA,
            self.BOSS_MAX_AREA,
            self.BOSS_MAX_SIZE,
        )

    @staticmethod
    def _pick_marker(mask, center, max_distance, min_area, max_area, max_size):
        """在离小地图内容中心 max_distance 内挑一个尺寸/面积符合的色块。"""
        count, _, stats, centers = cv2.connectedComponentsWithStats(mask, 8)
        best = None
        best_score = float("inf")
        for index in range(1, count):
            x, y, w, h, area = (int(value) for value in stats[index])
            if not (min_area <= area <= max_area):
                continue
            if w > max_size[0] or h > max_size[1]:
                continue
            cx, cy = float(centers[index][0]), float(centers[index][1])
            distance = ((cx - center[0]) ** 2 + (cy - center[1]) ** 2) ** 0.5
            if distance > max_distance:
                continue
            score = distance - area * 0.1
            if score < best_score:
                best_score = score
                best = (int(cx), int(cy))
        return best

    def _find_question(self, panel, content):
        """模板匹配问号图标；返回面板内坐标和匹配分数。"""
        template = self._question_template
        if template is None:
            return None, 0.0
        # 问号所在房间的绿色更暗，可能落在内容外接框外，搜索范围要比外接框宽
        margin = self.MARKER_MARGIN
        x0 = max(0, content[0] - margin)
        y0 = max(0, content[1] - margin)
        x1 = min(panel.shape[1], content[2] + margin)
        y1 = min(panel.shape[0], content[3] + margin)
        gray = cv2.cvtColor(panel[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        best_score = 0.0
        best_point = None
        for scale in QUESTION_SCALES:
            width = int(round(template.shape[1] * scale))
            height = int(round(template.shape[0] * scale))
            if width >= gray.shape[1] or height >= gray.shape[0]:
                continue
            scaled = cv2.resize(template, (width, height), interpolation=cv2.INTER_AREA)
            result = cv2.matchTemplate(gray, scaled, cv2.TM_CCOEFF_NORMED)
            _, score, _, location = cv2.minMaxLoc(result)
            if score > best_score:
                best_score = float(score)
                best_point = (
                    x0 + location[0] + width // 2,
                    y0 + location[1] + height // 2,
                )
        if best_point is None or best_score < self.question_threshold:
            return None, best_score
        return best_point, best_score

    def _room_centers(self, green) -> List[Tuple[int, int]]:
        """房间质心列表（面板局部坐标）。

        不能用 connectedComponents 的质心：小地图上房间之间由亮绿色**通道**
        连成一条，整条走廊会被算成一个连通域。实测一屏 6 个房间只识别出 2 个，
        「当前在哪个房间 / 上一个房间是哪个」因此完全不可用。

        房间和通道的宽度差别很明显（实测房间 ≥14px、通道 ≤6px），
        所以按行/列投影切块，宽块是房间、窄条是通道。
        """
        boxes = self._room_boxes(green)
        return [(int((x0 + x1) / 2), int((y0 + y1) / 2)) for x0, y0, x1, y1 in boxes]

    def _room_boxes(self, green) -> List[Tuple[int, int, int, int]]:
        """把绿色掩码切成房间块，返回 (x0, y0, x1, y1) 列表。

        做法：先找纵向的「房间行带」（行投影的高峰段），
        再在每个行带内按列投影切出宽块。这样水平走廊和上下分支都能表达。
        """
        rows = green.sum(axis=1)
        row_threshold = max(3, int(green.shape[1] * 0.06))
        bands = self._runs(rows >= row_threshold)
        if not bands:
            return []

        boxes: List[Tuple[int, int, int, int]] = []
        for y0, y1 in bands:
            band = green[y0 : y1 + 1, :]
            cols = band.sum(axis=0)
            # 房间在这一行带内占据大部分高度；通道只占中间一条
            col_threshold = max(2, int((y1 - y0 + 1) * 0.45))
            for x0, x1 in self._runs(cols >= col_threshold):
                width = x1 - x0 + 1
                if width < self.ROOM_MIN_WIDTH:
                    continue  # 通道
                if width > self.ROOM_MAX_WIDTH:
                    continue  # 异常大块（面板边框/误连）
                boxes.append((x0, y0, x1, y1))
        return boxes

    @staticmethod
    def _runs(mask) -> List[Tuple[int, int]]:
        """一维布尔数组里连续 True 的区间（闭区间）。"""
        runs: List[Tuple[int, int]] = []
        start = None
        for index, value in enumerate(mask):
            if value and start is None:
                start = index
            elif not value and start is not None:
                runs.append((start, index - 1))
                start = None
        if start is not None:
            runs.append((start, len(mask) - 1))
        return runs

    # ---- 方向 ----

    @staticmethod
    def _direction(a, b) -> Optional[str]:
        dx = b[0] - a[0]
        dy = b[1] - a[1]
        if dx == 0 and dy == 0:
            return None
        if abs(dx) >= abs(dy):
            return "right" if dx > 0 else "left"
        return "down" if dy > 0 else "up"

    @staticmethod
    def _boss_direction(player, boss) -> Optional[str]:
        if player is None or boss is None:
            return None
        return MinimapParser._direction(player, boss)

    @staticmethod
    def _distance(a, b) -> float:
        return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5
