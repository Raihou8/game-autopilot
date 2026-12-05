from __future__ import annotations

import re
from typing import Iterable, Sequence

import cv2
import numpy as np

from ....core.types import Point, Size
from ....core.vision.ocr import TextItem, label_click_point
from ..config import DungeonMode
from ..nav.minimap import MinimapParser

TOWN_KEYWORDS = ("频道", "冒险指南", "分解机")
SELECT_SCREEN_KEYWORDS = ("游戏开始", "创建角色")
MENU_KEYWORDS = ("选择菜单", "游戏设置")
WORLD_MAP_KEYWORDS = ("收藏推荐", "传送点移动")
ENTER_PROMPT_KEYWORDS = ("进入地下城", "选择难度", "入场时消耗疲劳值", "所需冒险家名望")
SELECTION_KEYWORDS = ENTER_PROMPT_KEYWORDS + ("选择地下城",) + WORLD_MAP_KEYWORDS
PROMPT_KEYWORDS = ("是否继续", "再次挑战", "选择其它地下城")
DANGER_MENU_WORDS = (
    "结束游戏",
    "游戏设置",
    "返回游戏",
    "公告",
    "设置",
    "选择角色",
    "角色选择",
    "游戏开始",
    "创建角色",
)
AD_POPUP_KEYWORDS = ("视频中心", "账号安全", "帐号安全", "官方论坛", "活动中心")


def joined(dets: Sequence[TextItem]) -> str:
    return "".join(item.text for item in dets)


def find(dets: Sequence[TextItem], keywords: Iterable[str]) -> TextItem | None:
    for item in dets:
        if any(keyword in item.text for keyword in keywords):
            return item
    return None


def find_keyword(dets: Sequence[TextItem], keyword: str) -> TextItem | None:
    for item in dets:
        if keyword in item.text:
            return item
    return None


def label_point(item: TextItem, label: str) -> Point | None:
    return label_click_point(item.text.strip(), item.bbox, label)


def is_town(dets: Sequence[TextItem]) -> bool:
    return find(dets, TOWN_KEYWORDS) is not None


def is_select_screen(dets: Sequence[TextItem]) -> bool:
    return find(dets, SELECT_SCREEN_KEYWORDS) is not None


def is_game_menu(dets: Sequence[TextItem]) -> bool:
    return find(dets, MENU_KEYWORDS) is not None


def is_world_map(dets: Sequence[TextItem]) -> bool:
    return find(dets, WORLD_MAP_KEYWORDS) is not None


def is_enter_prompt(dets: Sequence[TextItem]) -> bool:
    return find(dets, ENTER_PROMPT_KEYWORDS) is not None


def is_selection_open(dets: Sequence[TextItem]) -> bool:
    return find(dets, SELECTION_KEYWORDS) is not None


def is_continue_prompt(dets: Sequence[TextItem]) -> bool:
    return find(dets, PROMPT_KEYWORDS) is not None


def in_top_right(item: TextItem, screen: Size) -> bool:
    width, height = screen
    x1, _y1, _x2, y2 = item.bbox
    return x1 >= width * 0.75 and y2 <= height * 0.08


def labels_grayed(
    image: np.ndarray,
    dets: Sequence[TextItem],
    labels: Sequence[str],
    dim_max_v: int = 150,
) -> bool:
    if image is None:
        return False
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    seen: list[bool] = []
    for item in dets:
        if item.text.strip() not in labels:
            continue
        x1, y1, x2, y2 = item.bbox
        crop = hsv[max(0, y1) : y2, max(0, x1) : x2]
        if crop.size == 0:
            continue
        seen.append(int(crop[:, :, 2].max()) < dim_max_v)
    return bool(seen) and all(seen)


def target_name(config, explicit: str | None = None) -> str:
    if explicit is not None:
        return explicit
    if config.dungeon.mode == DungeonMode.WHITE_MAP:
        return config.white_map.dungeon_name or ""
    return config.dungeon.target or ""


def minimap_visible(image: np.ndarray, region=None) -> bool:
    """白图小地图（绿色房间 + 角色标记）可见，说明在副本内。"""
    if image is None or getattr(image, "size", 0) == 0:
        return False
    try:
        return MinimapParser(region=region).parse(image).valid
    except Exception:
        return False


def in_dungeon(
    image: np.ndarray,
    dets: Sequence[TextItem],
    target: str,
    minimap: bool = False,
    minimap_region=None,
) -> bool:
    """副本专属证据；刻意避开城镇 HUD 的关键词，防止把城镇误判成副本。"""
    if find(dets, ("再次挑战",)) is not None:
        return True

    screen = (image.shape[1], image.shape[0]) if image is not None else (0, 0)
    core = target.replace(":", "：").split("：")[-1].strip()
    if core:
        for item in dets:
            if in_top_right(item, screen) and core in item.text:
                return True

    if minimap and minimap_visible(image, minimap_region):
        return True

    return labels_grayed(image, dets, ("团队频道", "选择角色", "选择频道"))


def find_menu_item_point(dets: Sequence[TextItem], label: str) -> Point | None:
    candidates: list[tuple[str, Point]] = []
    for item in dets:
        raw = item.text.strip()
        if label not in raw:
            continue
        if any(word in raw for word in DANGER_MENU_WORDS if word != label):
            continue
        point = label_click_point(raw, item.bbox, label)
        if point is not None:
            candidates.append((raw, point))
    if not candidates:
        return None
    return min(candidates, key=lambda entry: len(entry[0]))[1]


def find_target_point(dets: Sequence[TextItem], target: str) -> Point | None:
    core = target.replace(":", "：").split("：")[-1].strip() or target
    for keyword in (target, core):
        for item in dets:
            if keyword not in item.text:
                continue
            return label_click_point(item.text.strip(), item.bbox, keyword) or item.center
    return None


def find_exact_button(dets: Sequence[TextItem], labels: Sequence[str]) -> Point | None:
    for item in dets:
        if item.text.strip() in labels:
            return item.center
    return None


def find_ad_confirm(dets: Sequence[TextItem]) -> Point | None:
    if not any(
        any(keyword in item.text for keyword in AD_POPUP_KEYWORDS) for item in dets
    ):
        return None
    return find_exact_button(dets, ("确认", "确 认", "确定"))


FATIGUE_PATTERN = re.compile(r"^\s*(\d{1,3})\s*[+*×xX]\s*(\d{1,3})")
POWER_PATTERN = re.compile(r"^[\d,]{3,}$")
FATIGUE_SLOT_PATTERN = re.compile(r"^\s*(\d{1,3})\s*[/|\\lIoO]\s*(\d{1,4})\s*$")
