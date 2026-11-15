from __future__ import annotations

import logging
from typing import Callable, Optional

from .config import CharacterSettings


class CharacterRotation:
    """配置的角色顺序与每个角色的刷图次数上限。"""

    def __init__(
        self,
        roles: list[CharacterSettings],
        start_name: str = "",
        end_name: str = "",
        log: Optional[logging.Logger] = None,
        on_activate: Optional[Callable[[CharacterSettings], None]] = None,
    ):
        self.roles = list(roles)
        self.end_name = (end_name or "").strip()
        self.log = log or logging.getLogger("autopilot")
        self._on_activate = on_activate
        self.index = self._find_index(start_name) if start_name else 0
        self.current: Optional[CharacterSettings] = (
            self.roles[self.index] if 0 <= self.index < len(self.roles) else None
        )

    def set_activation_callback(self, callback: Callable[[CharacterSettings], None]) -> None:
        self._on_activate = callback

    def _find_index(self, name: str) -> int:
        needle = (name or "").strip()
        for index, role in enumerate(self.roles):
            if role.id == needle or role.name == needle:
                return index
        return 0

    def _find_role(self, name: str) -> Optional[CharacterSettings]:
        needle = (name or "").strip()
        if not needle:
            return None
        for role in self.roles:
            if role.id == needle or role.name == needle:
                return role
        for role in self.roles:
            if role.name and (role.name in needle or needle in role.name):
                return role
        return None

    def activate(
        self, ocr_name: str = "", advance_if_unknown: bool = True
    ) -> Optional[CharacterSettings]:
        """优先按 OCR 角色名匹配，匹配不到再按配置顺序轮换。"""
        if not self.roles:
            self.current = None
            return None
        role = self._find_role(ocr_name)
        if role is not None:
            self.index = self.roles.index(role)
        elif advance_if_unknown:
            self.index += 1
            if self.index >= len(self.roles):
                self.index = 0
            role = self.roles[self.index]
        else:
            role = self.current
        if role is None:
            return None
        self.current = role
        if self._on_activate is not None:
            self._on_activate(role)
        return role

    def advance(self) -> Optional[CharacterSettings]:
        current = self.current
        if current is not None and self.end_name and (
            current.id == self.end_name or current.name == self.end_name
        ):
            self.log.info("已到达轮换终点角色「%s」", current.name or current.id)
            return None
        self.index += 1
        if self.index >= len(self.roles):
            return None
        role = self.roles[self.index]
        self.current = role
        if self._on_activate is not None:
            self._on_activate(role)
        return role

    def apply_current(self) -> None:
        if self.current is not None and self._on_activate is not None:
            self._on_activate(self.current)
