from __future__ import annotations

_LABELS = {
    "monster": "怪物",
    "elite": "精英怪",
    "boss": "Boss",
    "boss_normal": "普通Boss",
    "boss_minimap": "小地图Boss",
    "door": "门",
    "boss_door": "Boss门",
    "article": "物品",
    "coin": "金币",
    "purple_card": "紫卡",
    "npc": "NPC",
    "player": "角色",
    "card_flip_ui": "翻牌界面",
    "continue_prompt": "继续提示",
    "pilgrimage_marker": "巡礼标记",
    "shop": "商店",
}


def label_text(label: str) -> str:
    return _LABELS.get(label, label)
