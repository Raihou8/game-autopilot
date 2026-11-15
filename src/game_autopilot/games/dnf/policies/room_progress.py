"""白图房间层：清怪、判定清空、检测换房间、给推进方向。"""

from __future__ import annotations

import logging
from enum import Enum
from typing import Optional

from ....core.observation import EntityRole, Observation
from ....core.recovery.stuck import frame_motion, to_motion_sample
from ..nav.path_planner import PathPlanner, RightwardPlanner

logger = logging.getLogger(__name__)

BOSS_LABELS = ("boss", "boss_minimap", "boss_normal")


class RoomState(str, Enum):
    CLEARING = "clearing"
    ADVANCING = "advancing"
    BOSS = "boss"


class RoomProgress:
    """只负责房间这一层；打谁、怎么走由策略决定。"""

    def __init__(
        self,
        room_clear_frames: int = 8,
        planner: Optional[PathPlanner] = None,
        room_change_motion: float = 25.0,
    ):
        self.room_clear_frames = max(1, int(room_clear_frames))
        self.planner = planner or RightwardPlanner()
        self.room_change_motion = float(room_change_motion)
        self.state = RoomState.CLEARING
        self.room_index = 0
        self.rooms_cleared = 0
        self.boss_rooms_seen = 0
        self._empty_frames = 0
        self._prev_sample = None

    def observe(self, obs: Observation, image=None) -> RoomState:
        motion = self._update_motion(image)

        if self._has_boss(obs):
            self._empty_frames = 0
            self.state = RoomState.BOSS
            return self.state

        if obs.has(EntityRole.ENEMY):
            self._empty_frames = 0
            self.state = RoomState.CLEARING
            return self.state

        self._empty_frames += 1
        if self._empty_frames < self.room_clear_frames:
            self.state = RoomState.CLEARING
            return self.state

        was_clearing = self.state is not RoomState.ADVANCING
        self.state = RoomState.ADVANCING
        if was_clearing:
            self.rooms_cleared += 1
            logger.info(
                "第 %d 间已清空，准备推进（共清 %d 间）",
                self.room_index,
                self.rooms_cleared,
            )
            if image is not None:
                self._prev_sample = to_motion_sample(image)
            return self.state

        if motion is not None and motion >= self.room_change_motion:
            self._enter_next_room()
        return self.state

    def _update_motion(self, image) -> Optional[float]:
        if image is None:
            return None
        sample = to_motion_sample(image)
        motion = (
            frame_motion(self._prev_sample, sample)
            if self._prev_sample is not None
            else None
        )
        self._prev_sample = sample
        return motion

    @staticmethod
    def _has_boss(obs: Observation) -> bool:
        return any(entity.label in BOSS_LABELS for entity in obs.of(EntityRole.ENEMY))

    def _enter_next_room(self) -> None:
        self.room_index += 1
        self._empty_frames = 0
        self.state = RoomState.CLEARING
        logger.info("进入第 %d 间", self.room_index)

    def advance_direction(self, obs: Observation, image=None) -> str:
        return self.planner.next_direction(self.room_index, image)

    def should_advance(self) -> bool:
        return self.state is RoomState.ADVANCING

    def is_boss_room(self) -> bool:
        return self.state is RoomState.BOSS

    def start_new_run(self) -> None:
        self.room_index = 0
        self.rooms_cleared = 0
        self.boss_rooms_seen = 0
        self._empty_frames = 0
        self._prev_sample = None
        self.state = RoomState.CLEARING

    def reset(self) -> None:
        self.start_new_run()
