from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

from ...core.observation import (
    Entity,
    EntityRole,
    Observation,
)
from ...core.types import Frame
from ...core.vision.base import RawDetection, run_detection
from .config import DnfConfig, DungeonMode
from .nav.minimap import MinimapParser


class UiFlag(str, Enum):
    CONTINUE_PROMPT = "continue_prompt"
    CARD_FLIP = "card_flip"
    PILGRIMAGE_MARKER = "pilgrimage_marker"
    SHOP = "shop"
    BAG_FULL = "bag_full"
    CHAR_SELECT = "char_select"
    DUNGEON_SELECT = "dungeon_select"
    TOWN = "town"


@dataclass(frozen=True)
class _Label:
    role: EntityRole
    name: str
    flag: UiFlag | None = None


LABELS: dict[str, _Label] = {
    "monster": _Label(EntityRole.ENEMY, "monster"),
    "elite": _Label(EntityRole.ENEMY, "elite"),
    "boss": _Label(EntityRole.ENEMY, "boss"),
    "boss-n": _Label(EntityRole.ENEMY, "boss_normal"),
    "boss-m": _Label(EntityRole.ENEMY, "boss_minimap"),
    "door": _Label(EntityRole.EXIT, "door"),
    "door_boss": _Label(EntityRole.EXIT, "boss_door"),
    "article": _Label(EntityRole.PICKUP, "article"),
    "coin": _Label(EntityRole.PICKUP, "coin"),
    "purple_card": _Label(EntityRole.PICKUP, "purple_card"),
    "brand": _Label(EntityRole.UI, "card_flip_ui", UiFlag.CARD_FLIP),
    "menu": _Label(EntityRole.UI, "continue_prompt", UiFlag.CONTINUE_PROMPT),
    "xunli": _Label(EntityRole.UI, "pilgrimage_marker", UiFlag.PILGRIMAGE_MARKER),
    "shop": _Label(EntityRole.UI, "shop", UiFlag.SHOP),
    "people": _Label(EntityRole.NPC, "npc"),
    "hero": _Label(EntityRole.PLAYER, "player"),
    "player": _Label(EntityRole.PLAYER, "player"),
    "minimap_hero": _Label(EntityRole.PLAYER, "minimap_hero"),
}


class DnfPerception:
    def __init__(self, detector, config: DnfConfig, fps: int = 30):
        self._detector = detector
        self._config = config
        self._fps = max(int(fps), 1)
        mode = config.dungeon.mode
        region = config.white_map.minimap.region
        # 门导航和“朝小地图 BOSS 推进”都要把小地图图标从真实目标里剔除。
        # 小地图窗口会随地图形状伸缩，所以每帧用 MinimapParser 定位面板内容，
        # 只把面板（含外圈标记）当禁区，避免误伤右上角屏幕里的真实角色/怪物。
        if mode == DungeonMode.WHITE_MAP and (
            config.white_map.navigation == "doors"
            or config.dungeon.rooms.planner == "minimap"
        ):
            self._minimap = MinimapParser(region=region)
        else:
            self._minimap = None
        self._allow_vertical = config.combat.allow_vertical_move
        self._vertical_limit = config.combat.attack_vertical_range
        self._present = False
        self._enemy_since: Optional[float] = None
        self._no_enemy_since: Optional[float] = None

    def reset(self) -> None:
        self._present = False
        self._enemy_since = None
        self._no_enemy_since = None

    def observe(self, frame: Frame) -> Observation:
        screen = frame.size
        results = run_detection(self._detector, frame.image) if self._detector else {}
        buckets: dict[EntityRole, list[Entity]] = {role: [] for role in EntityRole}
        ui: set[str] = set()
        raw: dict[str, tuple[Entity, ...]] = {}
        minimap_rect = self._minimap_rect(frame.image, screen)

        for model_name, result in results.items():
            mapped: list[Entity] = []
            for detection in result.detections:
                entity, label = self._map(detection)
                if entity is None or label is None:
                    continue
                mapped.append(entity)
                if label.flag is not None:
                    ui.add(label.flag.value)
                if label.name == "minimap_hero":
                    continue
                if minimap_rect is not None and self._in_rect(entity.center, minimap_rect):
                    continue
                buckets[label.role].append(entity)
            raw[model_name] = tuple(mapped)

        player = self._resolve_player(buckets)
        enemies = buckets[EntityRole.ENEMY]
        if player is not None and not self._allow_vertical:
            enemies = [
                enemy
                for enemy in enemies
                if abs(enemy.center[1] - player.center[1]) <= self._vertical_limit
            ]
        buckets[EntityRole.ENEMY] = enemies

        present = self._update_combat(len(enemies), frame.captured_at)
        return Observation(
            frame_index=frame.index,
            screen=screen,
            player=player,
            entities={role: tuple(items) for role, items in buckets.items()},
            ui=frozenset(ui),
            raw=raw,
            signals={
                "enemies": present,
                "enemies_visible": bool(enemies),
            },
        )

    def _map(self, detection: RawDetection) -> tuple[Entity | None, _Label | None]:
        label = LABELS.get(detection.class_name.strip().lower())
        if label is None:
            return None, None
        entity = Entity(
            label=label.name,
            role=label.role,
            confidence=detection.confidence,
            bbox=detection.bbox,
            center=detection.center,
            size=detection.size,
        )
        return entity, label

    def _minimap_rect(self, image, screen):
        if self._minimap is None:
            return None
        rect = self._minimap.content_rect(image)
        if rect is None:
            return None
        # 外圈还要覆盖玩家箭头/BOSS 图标
        margin = MinimapParser.MARKER_MARGIN
        x, y, w, h = rect
        x0 = max(0, x - margin)
        y0 = max(0, y - margin)
        x1 = min(screen[0], x + w + margin)
        y1 = min(screen[1], y + h + margin)
        return x0, y0, x1, y1

    @staticmethod
    def _in_rect(point, rect) -> bool:
        x0, y0, x1, y1 = rect
        return x0 <= point[0] <= x1 and y0 <= point[1] <= y1

    @staticmethod
    def _resolve_player(buckets: dict[EntityRole, list[Entity]]) -> Entity | None:
        players = [entity for entity in buckets[EntityRole.PLAYER] if entity.label == "player"]
        if players:
            return max(players, key=lambda entity: entity.confidence)
        npcs = buckets[EntityRole.NPC]
        if npcs:
            return max(npcs, key=lambda entity: entity.area)
        return None

    def _update_combat(self, count: int, now: float) -> bool:
        enter_seconds = self._config.combat.enter_frames / self._fps
        exit_seconds = self._config.combat.exit_frames / self._fps

        if count > 0:
            self._no_enemy_since = None
            if self._present:
                return True
            if self._enemy_since is None:
                self._enemy_since = now
            if now - self._enemy_since >= enter_seconds:
                self._present = True
            return self._present

        self._enemy_since = None
        if not self._present:
            return False
        if self._no_enemy_since is None:
            self._no_enemy_since = now
        if now - self._no_enemy_since >= exit_seconds:
            self._present = False
        return self._present
