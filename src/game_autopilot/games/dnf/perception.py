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


def needs_minimap(config: DnfConfig) -> bool:
    """是否需要解析小地图。

    感知、录制、推理必须用同一个判据，否则特征里的小地图通道会静默全零；
    而全零不会报错，只会表现成"白图怎么学都学不会"。
    """
    if config.dungeon.mode != DungeonMode.WHITE_MAP:
        return False
    return (
        config.white_map.navigation == "doors"
        or config.dungeon.rooms.planner == "minimap"
    )


class DnfPerception:
    def __init__(self, detector, config: DnfConfig, fps: int = 30):
        self._detector = detector
        self._config = config
        self._fps = max(int(fps), 1)
        region = config.white_map.minimap.region
        # 门导航和“朝小地图 BOSS 推进”都需要把小地图里的图标从真实目标里剔除。
        # 小地图窗口会随地图形状伸缩，所以每帧用 MinimapParser 定位面板内容，
        # 只把面板（含外圈标记）当禁区，避免误伤右上角屏幕里的真实角色/怪物。
        if needs_minimap(config):
            self._minimap = MinimapParser(region=region)
        else:
            self._minimap = None
        self._allow_vertical = config.combat.allow_vertical_move
        self._vertical_limit = config.combat.attack_vertical_range
        self._present = False
        self._enemy_since: Optional[float] = None
        self._no_enemy_since: Optional[float] = None
        # 小地图解析要跑模板匹配，按 interval 节流；特征提取每帧都要读，
        # 所以结果必须留在感知层，录制和推理才能看到同一份状态。
        self._minimap_interval = float(config.white_map.minimap.interval)
        self._minimap_state = None
        self._minimap_at = 0.0

    def reset(self) -> None:
        self._present = False
        self._enemy_since = None
        self._no_enemy_since = None
        self._minimap_state = None
        self._minimap_at = 0.0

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
            # 纵向过滤只为排除"不同层"的怪，不能按中心点死磕阈值：
            # 大体积 Boss（如深渊 360x317 的最终调律者）中心天然偏上，
            # 实测 center_y 比角色高 81~93px，刚好卡在 80 的门槛外，
            # 结果每帧都被丢弃 —— 模型其实 100% 检出（conf 0.80~0.85），
            # 表现出来却是"Boss 检测时有时无、卡在 Boss 房不动"。
            # 因此用**包围盒边缘**判断纵向重叠，并按目标高度给足余量。
            enemies = [
                enemy
                for enemy in enemies
                if self._vertical_overlap(player, enemy)
            ]
        buckets[EntityRole.ENEMY] = enemies

        present = self._update_combat(len(enemies), frame.captured_at)
        minimap = self._update_minimap(frame)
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
                "minimap": minimap,
            },
        )

    def _update_minimap(self, frame: Frame):
        """按 interval 解析小地图，两次解析之间返回上一次的结果。

        模板匹配单次开销不低，30fps 每帧都跑会把主循环拖慢；
        小地图的房间变化远慢于帧率，节流不影响可用性。
        """
        if self._minimap is None:
            return None
        if self._minimap_state is not None:
            if frame.captured_at - self._minimap_at < self._minimap_interval:
                return self._minimap_state
        self._minimap_at = frame.captured_at
        try:
            self._minimap_state = self._minimap.parse(frame.image)
        except Exception:
            # 小地图解析失败不该中断整个感知；保留上一次的有效状态
            pass
        return self._minimap_state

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

    def _vertical_overlap(self, player: Entity, enemy: Entity) -> bool:
        """目标与角色是否在同一纵向层（看包围盒重叠，不看中心点）。

        中心点判定对体积大的 Boss 不成立：Boss 站在地上，包围盒从脚下往上
        延伸一大截，中心自然高于角色中心。实测深渊 Boss 与角色中心相差
        81~93px，刚好超过 `attack_vertical_range`(80)，整只 Boss 每帧被丢弃。
        改为比较纵向范围的重叠/间隙，再保留原来的阈值作为宽容带。
        """
        _, p_top, _, p_bottom = player.bbox
        _, e_top, _, e_bottom = enemy.bbox
        gap = max(0, max(p_top, e_top) - min(p_bottom, e_bottom))
        return gap <= self._vertical_limit

    def _update_combat(self, count: int, now: float) -> bool:
        """战斗防抖：进入看「时间窗内是否出现过敌人」，离开看连续缺席时长。

        进入不能要求「连续 N 帧都检出」：Boss 模型召回只有两成左右，
        实测 8 秒里只有 3 帧检出。用连续帧计数会永远凑不齐，状态机
        一直停在 playing，而 playing 分支遇到敌人时不再放技能 ——
        表现就是「卡在 Boss 房，站着不动也不放技能」。
        改为「距上次检出敌人在 enter_seconds 以内就算在战斗」。
        """
        enter_seconds = self._config.combat.enter_frames / self._fps
        exit_seconds = self._config.combat.exit_frames / self._fps

        if count > 0:
            self._no_enemy_since = None
            self._enemy_since = now
            self._present = True
            return True

        if not self._present:
            return False

        # 已经进入战斗：敌人要连续缺席 exit_seconds 才退出。
        # 用「上次检出时间」而不是「第一帧没检出的时间」，
        # 这样稀疏检出不会把战斗状态提前清掉。
        if self._enemy_since is None:
            self._present = False
            return False
        if now - self._enemy_since < max(exit_seconds, enter_seconds):
            if self._no_enemy_since is None:
                self._no_enemy_since = now
            return True

        self._present = False
        self._no_enemy_since = now
        return False
