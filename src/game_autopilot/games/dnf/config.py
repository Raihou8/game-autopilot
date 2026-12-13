from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class DungeonMode(str, Enum):
    ABYSS = "abyss"
    WHITE_MAP = "white_map"


class MoveKeys(_Strict):
    left: str = "left"
    right: str = "right"
    up: str = "up"
    down: str = "down"


class KeySettings(_Strict):
    move: MoveKeys = Field(default_factory=MoveKeys)
    attack: str = "x"
    jump: str = "space"
    continue_key: str = Field("f10", alias="continue")
    switch_dungeon: str = "f11"
    return_town: str = "f12"
    pickup: str = "right_ctrl"
    confirm: str = "space"
    cancel: str = "esc"


class AbilitySettings(_Strict):
    id: str
    keys: list[str]
    cooldown: float = Field(10.0, gt=0)
    labels: list[str] = Field(default_factory=list)
    max_per_trigger: int = Field(1, ge=1)

    @field_validator("keys")
    @classmethod
    def _keys_required(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("技能按键不能为空")
        return value


class BuffSettings(_Strict):
    keys: list[str]
    cooldown: float = Field(30.0, gt=0)


class CharacterSettings(_Strict):
    id: str
    name: str = ""
    runs: int = Field(16, ge=1)
    move_speed: float = Field(1.0, gt=0)
    press_sleep: float = Field(0.55, gt=0)
    run_sleep: float = Field(0.075, gt=0)
    buff_sleep: float = Field(0.3, ge=0)
    abilities: list[AbilitySettings] = Field(default_factory=list)
    buffs: list[BuffSettings] = Field(default_factory=list)


class CharactersSettings(_Strict):
    start_name: str = ""
    end_name: str = ""
    roles: list[CharacterSettings] = Field(default_factory=list)


class PromptSettings(_Strict):
    advance_delay: float = Field(0.6, ge=0)
    retry_interval: float = Field(0.8, ge=0)
    max_retries: int = Field(3, ge=0)
    pickup_delay: float = Field(1.0, ge=0)


class FallbackSettings(_Strict):
    switch_max: int = Field(3, ge=0)
    entry_timeout: float = Field(60.0, ge=0)


class FatigueSettings(_Strict):
    reserve: int = Field(0, ge=0)
    min_to_switch: int = Field(100, ge=0)
    min_power: int = Field(70000, ge=0)
    region: list[float] | None = None


class EntrySettings(_Strict):
    load_timeout: float = Field(25.0, ge=0)
    selection_timeout: float = Field(5.0, ge=0)
    walk_poll: float = Field(0.15, gt=0)
    walk_still_samples: int = Field(4, ge=0)
    walk_right_timeout: float = Field(6.0, ge=0)
    walk_left_timeout: float = Field(4.0, ge=0)
    selection_panel_region: list[float] | None = None


class LoadingSettings(_Strict):
    timeout: float = Field(0.4, ge=0)


class RoomSettings(_Strict):
    clear_frames: int = Field(8, ge=1)
    change_motion: float = Field(25.0, ge=0)
    planner: Literal["rightward", "minimap"] = "rightward"


class TownRecoverySettings(_Strict):
    interval: float = Field(15.0, ge=0)
    max_attempts: int = Field(3, ge=0)


class DungeonSettings(_Strict):
    mode: DungeonMode = DungeonMode.ABYSS
    max_runs: int = Field(23, ge=1)
    target: str = "深渊:最终调律者"
    auto_enter: bool = True
    door_reach_distance: float = Field(60.0, gt=0)
    character_button_pos: list[int] | None = None
    prompt: PromptSettings = Field(default_factory=PromptSettings)
    fallback: FallbackSettings = Field(default_factory=FallbackSettings)
    fatigue: FatigueSettings = Field(default_factory=FatigueSettings)
    entry: EntrySettings = Field(default_factory=EntrySettings)
    loading: LoadingSettings = Field(default_factory=LoadingSettings)
    rooms: RoomSettings = Field(default_factory=RoomSettings)
    town_recovery: TownRecoverySettings = Field(default_factory=TownRecoverySettings)


class CombatSettings(_Strict):
    attack_range: int = Field(150, gt=0)
    attack_vertical_range: int = Field(80, gt=0)
    skill_range: int = Field(40, ge=0)
    ability_labels: dict[str, int] = Field(
        default_factory=lambda: {"monster": 1, "boss": 2, "boss_minimap": 2}
    )
    trigger_interval: float = Field(1.0, ge=0)
    enter_frames: int = Field(2, ge=1)
    exit_frames: int = Field(8, ge=1)
    excluded_keys: list[str] = Field(default_factory=lambda: ["q"])
    approach_threshold: int = Field(150, gt=0)
    attack_interval: float = Field(0.15, ge=0)
    screen_edge_margin: int = Field(100, ge=0)
    allow_vertical_move: bool = False
    reference_distance: float = Field(150, gt=0)
    max_hold: float = Field(1.2, gt=0)


class DoorSettings(_Strict):
    source: Literal["model", "hsv", "both"] = "model"
    confidence: float = Field(0.5, ge=0, le=1)
    merge_radius: float = Field(24.0, gt=0)
    stable_frames: int = Field(4, ge=1)
    window_frames: int = Field(8, ge=1)
    stability_radius: float = Field(16.0, gt=0)
    wait_seconds: float = Field(0.45, ge=0)
    track_radius: float = Field(60.0, gt=0)


class PathEnterSettings(_Strict):
    radius: float = Field(26.0, gt=0)
    vertical_tolerance: float = Field(45.0, gt=0)
    timeout: float = Field(2.5, gt=0)
    foot_offset: int = 45
    vertical_scout: bool = True
    vertical_scout_step: float = Field(60.0, gt=0)
    vertical_scout_timeout: float = Field(1.8, gt=0)
    vertical_scout_settle: float = Field(0.35, ge=0)


class MinimapSettings(_Strict):
    region: list[float] | None = None
    interval: float = Field(0.12, gt=0)
    timeout: float = Field(1.5, ge=0)
    room_change_radius: float = Field(8.0, gt=0)
    question_template: str = "data/ui_templates/minimap_question.png"
    question_threshold: float = Field(0.75, ge=0, le=1)


class WhiteMapSettings(_Strict):
    navigation: Literal["rooms", "doors"] = "doors"
    dungeon_name: str = "生命巡礼"
    minimap: MinimapSettings = Field(default_factory=MinimapSettings)
    door: DoorSettings = Field(default_factory=DoorSettings)
    enter: PathEnterSettings = Field(default_factory=PathEnterSettings)


class MysteryShopSettings(_Strict):
    enabled: bool = True
    templates: list[str] = Field(default_factory=list)
    match_threshold: float = Field(0.5, ge=0, le=1)
    check_interval: float = Field(1.0, ge=0)
    close_key: str = "esc"
    screenshot_dir: str | None = "data/shop_screenshots"


class BagCleanerSettings(_Strict):
    enabled: bool = True
    icon_templates: list[str] = Field(default_factory=list)
    match_threshold: float = Field(0.72, ge=0, le=1)
    close_key: str = "esc"
    check_interval: float = Field(1.0, ge=0)
    cooldown: float = Field(3.0, ge=0)
    open_timeout: float = Field(3.0, ge=0)
    disassemble_wait: float = Field(3.0, ge=0)


class CardFlipSettings(_Strict):
    enabled: bool = True
    purple_priority: bool = True
    random_selection: bool = True


class StuckRecoverySettings(_Strict):
    motion_threshold: float = Field(1.0, ge=0)
    stuck_frames: int = Field(6, ge=1)
    sample_width: int = Field(160, gt=0)
    crop_top_ratio: float = Field(0.12, ge=0, le=1)
    crop_bottom_ratio: float = Field(0.22, ge=0, le=1)
    stage_duration: float = Field(0.45, ge=0)
    max_stages: int = Field(4, ge=1)
    timeout: float = Field(8.0, gt=0)
    cooldown: float = Field(5.0, ge=0)
    attempt_reset: float = Field(3.0, ge=0)
    jump_key: str = "space"


class OcrSettings(_Strict):
    enabled: bool = True
    use_gpu: bool = False
    det_model_dir: str = ""
    rec_model_dir: str = ""
    cls_model_dir: str = ""


class DnfConfig(_Strict):
    keys: KeySettings = Field(default_factory=KeySettings)
    characters: CharactersSettings = Field(default_factory=CharactersSettings)
    dungeon: DungeonSettings = Field(default_factory=DungeonSettings)
    combat: CombatSettings = Field(default_factory=CombatSettings)
    white_map: WhiteMapSettings = Field(default_factory=WhiteMapSettings)
    mystery_shop: MysteryShopSettings = Field(default_factory=MysteryShopSettings)
    bag_cleaner: BagCleanerSettings = Field(default_factory=BagCleanerSettings)
    card_flip: CardFlipSettings = Field(default_factory=CardFlipSettings)
    stuck_recovery: StuckRecoverySettings = Field(default_factory=StuckRecoverySettings)
    ocr: OcrSettings = Field(default_factory=OcrSettings)
