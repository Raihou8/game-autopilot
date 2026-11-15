from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Optional

import cv2
import numpy as np

from ..types import Direction

logger = logging.getLogger(__name__)

STAGE_NAMES = ("back_off", "alternate", "jump", "release")


@dataclass(frozen=True)
class StuckSettings:
    motion_threshold: float = 1.0
    stuck_frames: int = 6
    sample_width: int = 160
    crop_top_ratio: float = 0.12
    crop_bottom_ratio: float = 0.22
    stage_duration: float = 0.45
    max_stages: int = 4
    timeout: float = 8.0
    cooldown: float = 5.0
    attempt_reset: float = 3.0
    jump_key: str = "space"


def to_motion_sample(
    image: np.ndarray,
    sample_width: int = 160,
    crop_top_ratio: float = 0.0,
    crop_bottom_ratio: float = 0.0,
) -> np.ndarray:
    height = image.shape[0]
    top = int(height * crop_top_ratio)
    bottom = int(height * (1.0 - crop_bottom_ratio))
    if bottom <= top:
        top, bottom = 0, height
    roi = image[top:bottom]
    if roi.shape[2] == 4:
        roi = roi[:, :, :3]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    scale = sample_width / gray.shape[1]
    return cv2.resize(
        gray,
        (sample_width, max(1, int(gray.shape[0] * scale))),
        interpolation=cv2.INTER_AREA,
    )


def frame_motion(previous: Optional[np.ndarray], current: Optional[np.ndarray]) -> float:
    if previous is None or current is None:
        return 0.0
    if previous.shape != current.shape:
        current = cv2.resize(current, (previous.shape[1], previous.shape[0]))
    return float(np.mean(cv2.absdiff(previous, current)))


class StuckRecovery:
    """基于画面的卡住检测与确定性分级恢复。"""

    def __init__(
        self,
        settings: StuckSettings,
        controller,
        movement,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.settings = settings
        self._controller = controller
        self._movement = movement
        self._clock = clock
        self._previous_sample: Optional[np.ndarray] = None
        self._stall_frames = 0
        self._stuck_direction: Optional[Direction] = None
        self._session_start: Optional[float] = None
        self._stage = 0
        self._stage_deadline = 0.0
        self._stage_saw_motion = False
        self._failed_sessions = 0
        self._cooldown_until = 0.0
        self._good_since: Optional[float] = None
        self._return_state: str = "playing"

    def update(self, image: np.ndarray, state_name: str) -> dict[str, object]:
        now = self._clock()
        sample = to_motion_sample(
            image,
            self.settings.sample_width,
            self.settings.crop_top_ratio,
            self.settings.crop_bottom_ratio,
        )
        motion = frame_motion(self._previous_sample, sample)
        self._previous_sample = sample

        if self._session_start is not None:
            if motion >= self.settings.motion_threshold:
                self._stage_saw_motion = True
            finished = self._advance(now)
            signals: dict[str, object] = {
                "stuck_detected": False,
                "stuck_return_state": self._return_state,
            }
            if finished:
                signals["recovery_done"] = True
            return signals

        self._decay(motion, now)
        if not self._movement.is_moving() or now < self._cooldown_until:
            self._stall_frames = 0
            return {"stuck_detected": False}

        self._stall_frames = (
            self._stall_frames + 1 if motion < self.settings.motion_threshold else 0
        )
        if self._stall_frames < self.settings.stuck_frames:
            return {"stuck_detected": False}

        self._stall_frames = 0
        self._stuck_direction = self._movement.get_direction()
        self._return_state = state_name
        self._begin_session(now)
        logger.info(
            "检测到卡住：方向=%s，画面变化=%.2f",
            self._stuck_direction.label if self._stuck_direction else "未知",
            motion,
        )
        return {
            "stuck_detected": True,
            "stuck_return_state": state_name,
            "stuck_direction": self._stuck_direction.value if self._stuck_direction else None,
        }

    def _decay(self, motion: float, now: float) -> None:
        moving = self._movement.is_moving()
        if not (moving and motion >= self.settings.motion_threshold):
            self._good_since = None
            return
        if self._good_since is None:
            self._good_since = now
        if self._failed_sessions and now - self._good_since >= self.settings.attempt_reset:
            self._failed_sessions = 0
            self._good_since = None

    def _begin_session(self, now: float) -> None:
        self._session_start = now
        self._stage = min(self._failed_sessions, self.settings.max_stages - 1)
        self._stage_saw_motion = False
        self._failed_sessions += 1
        self._arm_stage(now)

    def _advance(self, now: float) -> bool:
        if now - self._session_start >= self.settings.timeout:
            return self._finish(now, exhausted=True)
        if now < self._stage_deadline:
            return False
        if self._stage_saw_motion:
            return self._finish(now, exhausted=False)
        self._stage += 1
        if self._stage >= self.settings.max_stages:
            return self._finish(now, exhausted=True)
        self._arm_stage(now)
        return False

    def _arm_stage(self, now: float) -> None:
        stage = STAGE_NAMES[min(self._stage, len(STAGE_NAMES) - 1)]
        reference = self._reference_distance()
        desired = self._stuck_direction or Direction.RIGHT
        if stage == "back_off":
            self._movement.step(desired.opposite, reference)
        elif stage == "alternate":
            self._movement.step(desired, reference * 1.5)
        elif stage == "jump":
            self._movement.step(desired, reference)
        else:
            self._movement.stop()
            self._controller.release_all_inputs()

        if stage == "jump":
            self._controller.key_press(self.settings.jump_key)

        hold = self._movement.hold_duration(reference)
        self._stage_deadline = now + max(self.settings.stage_duration, hold)
        self._stage_saw_motion = False

    def _reference_distance(self) -> float:
        model = getattr(self._movement, "model", None)
        return float(getattr(model, "reference_distance", 150.0))

    def _finish(self, now: float, exhausted: bool) -> bool:
        self._movement.stop()
        self._session_start = None
        self._stage_saw_motion = False
        self._cooldown_until = now + self.settings.cooldown
        if exhausted:
            logger.warning("卡住恢复已用尽 %d 级", self.settings.max_stages)
        else:
            self._failed_sessions = 0
            logger.info("卡住恢复成功（第 %d 级）", self._stage)
        return True

    def cancel(self) -> dict[str, object]:
        """工作流接管操作时取消本轮恢复，避免在提示/商店界面上按键。"""
        if self._session_start is None:
            return {}
        self._movement.stop()
        self._session_start = None
        self._stage_saw_motion = False
        self._failed_sessions = 0
        self._cooldown_until = self._clock() + self.settings.cooldown
        logger.info("工作流接管，取消本轮卡住恢复")
        return {
            "stuck_detected": False,
            "recovery_done": True,
            "stuck_return_state": self._return_state,
        }

    def reset(self) -> None:
        self._previous_sample = None
        self._stall_frames = 0
        self._session_start = None
        self._failed_sessions = 0
        self._cooldown_until = 0.0
        self._good_since = None
