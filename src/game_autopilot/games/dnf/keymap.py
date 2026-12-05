from __future__ import annotations

from ...core.controls.keymap import Ability, KeyMap
from ...core.types import Direction
from .config import CharacterSettings, DnfConfig


def build_keymap(config: DnfConfig, character: CharacterSettings | None = None) -> KeyMap:
    keys = config.keys
    abilities = tuple(
        Ability(
            id=ability.id,
            keys=tuple(ability.keys),
            cooldown=ability.cooldown,
            labels=frozenset(ability.labels),
            max_per_trigger=ability.max_per_trigger,
            cast_time=ability.cast_time,
        )
        for ability in (character.abilities if character is not None else [])
    )
    return KeyMap(
        move={
            Direction.LEFT: keys.move.left,
            Direction.RIGHT: keys.move.right,
            Direction.UP: keys.move.up,
            Direction.DOWN: keys.move.down,
        },
        attack=keys.attack,
        jump=keys.jump,
        abilities=abilities,
        ui={
            "continue": keys.continue_key,
            "switch_dungeon": keys.switch_dungeon,
            "return_town": keys.return_town,
            "pickup": keys.pickup,
            "confirm": keys.confirm,
            "cancel": keys.cancel,
        },
    )
