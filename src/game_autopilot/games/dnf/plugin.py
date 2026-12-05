from __future__ import annotations

from pathlib import Path

from ...core.execution import AbilityQueue, CombatHandler
from ...core.ports import GameComponents, GameDeps, GamePlugin
from ...core.types import Direction
from .character_history import DailyCharacterLog
from .config import DnfConfig, DungeonMode
from .flows.bag_cleaner import BagCleaner
from .flows.card_flip import CardFlipWorkflow
from .flows.character_switch import CharacterSwitcher, CharacterSwitchWorkflow
from .flows.continue_prompt import ContinuePromptWorkflow
from .flows.dungeon_entry import DungeonEntryWorkflow
from .flows.fatigue import FatigueReader
from .flows.mystery_shop import MysteryShop
from .flows.town_recovery import TownRecoveryWorkflow
from .keymap import build_keymap
from .labels import label_text
from .perception import DnfPerception
from .policies.abyss import AbyssPolicy
from .policies.white_map import WhiteMapPolicy
from .policies.white_map_doors import WhiteMapDoorPolicy
from .rotation import CharacterRotation
from .session import DnfSession
from .states import build_state_machine


def _with_learned(config: DnfConfig, fallback, deps: GameDeps):
    """把视觉导航策略包在确定性策略外层。

    分工是固定的：导航（找门、走位）由模型负责，几何导航逻辑不再参与；
    战斗与宏流程仍走确定性策略。模型只学了移动，没有攻击/技能标签。
    """
    from ...learn.act_spec import ObservationSpec
    from ...learn.nav_policy import NavPolicy, NavPolicySettings, NavRoutingPolicy

    settings = NavPolicySettings(
        model_path=config.learned.model_path,
        meta_path=config.learned.meta_path,
        hold_periods=config.learned.hold_periods,
        threshold=config.learned.hold_threshold,
        deadzone=config.learned.deadzone,
        dry_run=config.learned.dry_run,
        shadow_log=config.learned.shadow_log,
    )
    nav = NavPolicy(
        controller=deps.controller,
        settings=settings,
        spec=ObservationSpec(),
        log_=deps.log,
    )
    deps.log.info(
        "导航策略：模型接管无敌房间的移动，战斗/宏流程走确定性策略"
        "（模型 %s，%s）",
        config.learned.model_path or "未配置",
        "dry_run 只观察" if config.learned.dry_run else "真实发键",
    )
    return NavRoutingPolicy(nav, fallback, log_=deps.log)


class DnfPlugin(GamePlugin):
    id = "dnf"
    config_model = DnfConfig

    def create(self, deps: GameDeps) -> GameComponents:
        config: DnfConfig = deps.config
        roles = config.characters.roles
        character = roles[0] if roles else None

        deps.movement.configure(
            reference_distance=config.combat.reference_distance,
            max_hold=config.combat.max_hold,
            stall_pixels=config.combat.stall_pixels,
            stall_frames=config.combat.stall_frames,
            kick_cooldown=config.combat.kick_cooldown,
        )
        deps.movement.set_keys(
            {
                Direction.LEFT: config.keys.move.left,
                Direction.RIGHT: config.keys.move.right,
                Direction.UP: config.keys.move.up,
                Direction.DOWN: config.keys.move.down,
            }
        )
        if character is not None:
            deps.movement.set_speed(
                character.move_speed, character.press_sleep, character.run_sleep
            )

        keymap = build_keymap(config, character)
        queue = AbilityQueue(
            keymap.abilities,
            deps.controller,
            excluded_keys=config.combat.excluded_keys,
        )
        combat = CombatHandler(
            settings=config.combat,
            controller=deps.controller,
            queue=queue,
            attack_key=keymap.attack,
            logger=deps.log,
            label_text=label_text,
        )

        perception = DnfPerception(
            deps.services.detector, config, fps=deps.core.runtime.target_fps
        )
        states = build_state_machine(config)

        history = DailyCharacterLog(log=deps.log)
        rotation = CharacterRotation(
            roles,
            start_name=config.characters.start_name,
            end_name=config.characters.end_name,
            log=deps.log,
        )
        session = DnfSession(max_runs=config.dungeon.max_runs, rotation=rotation)
        switcher = CharacterSwitcher(config, history, deps.log)

        if config.dungeon.mode == DungeonMode.ABYSS:
            policy = AbyssPolicy(config, combat, session, deps.log)
        elif config.dungeon.mode == DungeonMode.WHITE_MAP:
            if config.white_map.navigation == "doors":
                policy = WhiteMapDoorPolicy(config, combat, session, deps.log)
            else:
                policy = WhiteMapPolicy(config, combat, session, deps.log)
        else:
            raise ValueError(f"未知的地下城模式：{config.dungeon.mode}")

        if config.learned.enabled:
            policy = _with_learned(config, policy, deps)

        bag = BagCleaner(config.bag_cleaner, deps.log)
        shop = MysteryShop(config.mystery_shop, deps.log)
        fatigue = FatigueReader(config.dungeon.fatigue, deps.log)

        workflows = [
            ContinuePromptWorkflow(config, session, deps.log, bag, shop, fatigue),
            CharacterSwitchWorkflow(
                config, session, switcher, shop, rotation, history, deps.log
            ),
            DungeonEntryWorkflow(config, session, deps.log),
            TownRecoveryWorkflow(config, session, switcher, deps.log),
            CardFlipWorkflow(config.card_flip, deps.log),
        ]

        def on_ready(executor) -> None:
            def apply_role(role) -> None:
                new_keymap = build_keymap(config, role)
                queue.reload(new_keymap.abilities)
                combat.set_attack_key(new_keymap.attack)
                executor.set_keymap(new_keymap)
                if role is not None:
                    deps.movement.set_speed(
                        role.move_speed, role.press_sleep, role.run_sleep
                    )
                    deps.log.info(
                        "已应用角色配置：%s（技能 %d 个，移动速度 %.2f）",
                        role.name or role.id,
                        len(new_keymap.abilities),
                        role.move_speed,
                    )
                else:
                    deps.log.info("没有角色配置，使用默认按键")

            rotation.set_activation_callback(apply_role)
            if rotation.current is not None:
                apply_role(rotation.current)

        return GameComponents(
            perception=perception,
            state_machine=states,
            policy=policy,
            workflows=workflows,
            keymap=keymap,
            combat=combat,
            session=session,
            on_ready=on_ready,
        )
