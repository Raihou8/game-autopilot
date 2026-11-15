from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .config import CharacterSettings
from .rotation import CharacterRotation


@dataclass
class DnfSession:
    max_runs: int
    rotation: Optional[CharacterRotation] = None
    current_role: Optional[CharacterSettings] = None
    # DNF 是否允许去选角页面换人。和配置里写了几个角色无关：
    # 是否能换、换谁，全部在选角页面按 OCR 结果判断。
    can_switch: bool = True

    runs: int = 0
    run_serial: int = 0
    fatigue_exhausted: bool = False
    wrong_dungeon: bool = False

    entry_required: bool = False
    switch_requested: bool = False
    switch_reason: str = ""
    switch_deadline: Optional[float] = None
    last_pick: Optional[dict] = None

    switch_failures: int = 0
    entry_failures: int = 0

    def __post_init__(self) -> None:
        if self.current_role is None and self.rotation is not None:
            self.current_role = self.rotation.current

    @property
    def run_limit(self) -> int:
        if self.current_role is not None:
            return int(self.current_role.runs)
        return int(self.max_runs)

    def should_rotate(self) -> bool:
        return self.runs >= self.run_limit

    def note_run_start(self) -> None:
        self.runs += 1
        self.run_serial += 1

    def reset_runs(self) -> None:
        self.runs = 0
        self.fatigue_exhausted = False

    def request_switch(self, reason: str) -> None:
        self.switch_requested = True
        self.switch_reason = reason

    def clear_switch(self) -> None:
        self.switch_requested = False
        self.switch_reason = ""

    def apply_role(self, role: Optional[CharacterSettings]) -> None:
        if role is not None:
            self.current_role = role
        self.reset_runs()

    def note_switch_failure(self) -> int:
        self.switch_failures += 1
        return self.switch_failures

    def note_entry_failure(self) -> int:
        self.entry_failures += 1
        return self.entry_failures
