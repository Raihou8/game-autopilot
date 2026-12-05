"""原始按键级动作表示。

语义动作（Move/Attack/Press）每帧只能表达一个动作，无法表达人手实际的
"跑动中同时丢技能 / 斜向走位 / 技能取消后摇"。模仿学习必须使用这一层的
表示：每帧实际按住哪些键 + 该帧发生了哪些按下沿。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

# Windows 虚拟键码 -> 规范键名。只列游戏会用到的键。
VK_NAMES: Mapping[int, str] = {
    0x25: "left",
    0x26: "up",
    0x27: "right",
    0x28: "down",
    0x20: "space",
    0x0D: "enter",
    0x1B: "esc",
    0x09: "tab",
    0xA0: "left_shift",
    0xA1: "right_shift",
    0xA2: "left_ctrl",
    0xA3: "right_ctrl",
    0x10: "shift",
    0x11: "ctrl",
    0x12: "alt",
    0xBE: "decimal",
    0xBC: "comma",
    0xBD: "minus",
    0xBB: "plus",
    0x6A: "multiply",
    0x6B: "add",
    0x6D: "subtract",
    0x6F: "divide",
    0x21: "page_up",
    0x22: "page_down",
    0x23: "end",
    0x24: "home",
    0x5B: "left_win",
    0x5C: "right_win",
}
VK_NAMES.update({0x30 + i: chr(0x30 + i) for i in range(10)})
VK_NAMES.update({0x41 + i: chr(0x41 + i).lower() for i in range(26)})
VK_NAMES.update({0x70 + i: f"f{i + 1}" for i in range(12)})

# 规范键名 -> Windows 虚拟键码：录制得到的是虚拟键码，这里只做反查。
NAME_VK: Mapping[str, int] = {name: vk for vk, name in VK_NAMES.items()}

# 永远不进入动作标签的键：误触会吞掉一次通关或取消"再次挑战"。
FORBIDDEN = frozenset(
    {"f10", "f11", "f12", "esc", "enter", "tab", "left_win", "right_win"}
)

MAX_KEYS = 32


@dataclass(frozen=True)
class ActionSpace:
    """固定顺序的按键标签空间，掩码按角色能力生成。"""

    keys: tuple[str, ...]

    def __post_init__(self) -> None:
        if len(self.keys) > MAX_KEYS:
            raise ValueError(f"按键数不能超过 {MAX_KEYS}：{len(self.keys)}")
        if len(set(self.keys)) != len(self.keys):
            raise ValueError("按键标签重复")
        bad = FORBIDDEN.intersection(self.keys)
        if bad:
            raise ValueError(f"禁止把通关/取消键作为动作：{sorted(bad)}")

    @property
    def size(self) -> int:
        return len(self.keys)

    def index(self) -> dict[str, int]:
        return {key: i for i, key in enumerate(self.keys)}

    def encode(self, held: Iterable[str]) -> int:
        index = self.index()
        mask = 0
        for key in held:
            bit = index.get(key)
            if bit is not None:
                mask |= 1 << bit
        return mask

    def decode(self, mask: int) -> tuple[str, ...]:
        return tuple(
            key for i, key in enumerate(self.keys) if mask & (1 << i)
        )

    def cooldown_slots(self, abilities: Sequence[str]) -> tuple[int, ...]:
        """技能 id -> 冷却通道下标（按技能顺序）。"""
        index = self.index()
        return tuple(index[key] for key in abilities if key in index)

    def to_dict(self) -> dict:
        return {"keys": list(self.keys), "size": self.size}


def build_action_space(
    move_keys: Iterable[str],
    attack_key: str,
    jump_key: str,
    pickup_key: str,
    ability_keys: Iterable[str],
) -> ActionSpace:
    """按固定顺序拼装标签空间；顺序必须跨录制/训练/推理一致。"""
    ordered: list[str] = []
    for key in move_keys:
        if key not in ordered:
            ordered.append(key)
    for key in (attack_key, jump_key, pickup_key):
        if key and key not in ordered:
            ordered.append(key)
    for key in ability_keys:
        if key and key not in ordered:
            ordered.append(key)
    return ActionSpace(tuple(ordered))


def union_ability_keys(roles: Sequence) -> list[str]:
    """所有角色技能键的并集；单模型多角色需要统一标签空间。"""
    keys: list[str] = []
    for role in roles:
        for ability in getattr(role, "abilities", ()) or ():
            for key in ability.keys:
                if key not in keys:
                    keys.append(key)
    return keys


@dataclass
class KeyTimeline:
    """按下/抬起时间戳，按任意时刻采样。

    录制时先原样记时间戳、建库阶段再决定动作对齐偏移，
    不需要因为对齐参数改动而重录。
    """

    events: list[tuple[float, int, bool]] = field(default_factory=list)
    _sorted: bool = True
    _cursor: int = 0
    _held: set[int] = field(default_factory=set)
    _pressed: set[int] = field(default_factory=set)

    def add(self, timestamp: float, vk: int, down: bool) -> None:
        self.events.append((float(timestamp), int(vk), bool(down)))
        self._sorted = False

    def _sort(self) -> None:
        if not self._sorted:
            self.events.sort(key=lambda item: item[0])
            self._sorted = True

    def advance(self, timestamp: float) -> tuple[set[int], set[int]]:
        """按时间顺序推进，返回 (当前按住, 上次采样后新按下)。

        逐帧录制必须用这个：每次调用只消费新事件，总代价是 O(事件数)。
        held_at 每次都从头扫，一小时数据会慢到不可用。
        时间戳必须单调递增，否则用 reset() 重新开始。
        """
        self._sort()
        while self._cursor < len(self.events):
            stamp, vk, down = self.events[self._cursor]
            if stamp > timestamp:
                break
            self._cursor += 1
            if down:
                if vk not in self._held:
                    self._held.add(vk)
                self._pressed.add(vk)
            else:
                self._held.discard(vk)
        pressed = set(self._pressed)
        self._pressed.clear()
        return set(self._held), pressed

    def reset(self) -> None:
        self._sort()
        self._cursor = 0
        self._held.clear()
        self._pressed.clear()

    def held_at(self, timestamp: float) -> set[int]:
        if not self._sorted:
            self.events.sort(key=lambda item: item[0])
            self._sorted = True
        held: set[int] = set()
        for stamp, vk, down in self.events:
            if stamp > timestamp:
                break
            if down:
                held.add(vk)
            else:
                held.discard(vk)
        return held

    def pressed_at(self, timestamp: float, window: float) -> set[int]:
        """窗口内发生按下沿的键。"""
        if not self._sorted:
            self.events.sort(key=lambda item: item[0])
            self._sorted = True
        return {
            vk
            for stamp, vk, down in self.events
            if down and timestamp - window <= stamp <= timestamp
        }

    def trim(self, before: float | None = None, after: float | None = None) -> None:
        self.events = [
            event
            for event in self.events
            if (before is None or event[0] >= before)
            and (after is None or event[0] <= after)
        ]
        self._sorted = False
