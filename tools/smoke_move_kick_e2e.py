"""端到端验证：真实策略 + 执行器 + 移动控制器，角色卡住时会自动重新按键。

场景：角色按着方向键但位置不变（技能后摇/贴墙），应自动重按让它跑起来。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(r"H:\AI\game-autopilot")
sys.path.insert(0, str(ROOT / "src"))

from game_autopilot.app.config_loader import load_config, project_root  # noqa: E402
from game_autopilot.core.actions import Move  # noqa: E402
from game_autopilot.core.controls.movement import MovementController  # noqa: E402
from game_autopilot.core.execution import (  # noqa: E402
    ActionExecutor,
    AbilityQueue,
    CombatHandler,
)
from game_autopilot.core.observation import Entity, EntityRole, Observation  # noqa: E402
from game_autopilot.core.types import Direction  # noqa: E402
from game_autopilot.games.dnf.keymap import build_keymap  # noqa: E402
from game_autopilot.games.dnf.policies.abyss import AbyssPolicy  # noqa: E402

config = load_config(root=project_root()).game
character = config.characters.roles[0]
keymap = build_keymap(config, character)

print("=" * 78)
print("配置确认")
print("=" * 78)
print(f"  stall_pixels   = {config.combat.stall_pixels}")
print(f"  stall_frames   = {config.combat.stall_frames}")
print(f"  kick_cooldown  = {config.combat.kick_cooldown}")


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class Rec:
    def __init__(self, clock):
        self.clock = clock
        self.held = set()
        self.downs = 0
        self.ups = 0

    def key_down(self, key):
        self.held.add(key)
        self.downs += 1

    def key_up(self, key):
        self.held.discard(key)
        self.ups += 1

    def key_press(self, key, duration=0.1):
        self.downs += 1
        self.ups += 1

    def release_all_inputs(self):
        self.held.clear()

    def is_foreground(self):
        return True


class Win:
    def is_foreground(self):
        return True

    def foreground_title(self):
        return "x"

    def client_screen_rect(self):
        raise AssertionError

    def click(self, *a, **k):
        pass


class Log:
    def info(self, *a, **k):
        pass

    def warning(self, *a, **k):
        pass

    def error(self, *a, **k):
        pass

    def debug(self, *a, **k):
        pass


def player(x):
    return Entity("player", EntityRole.PLAYER, 0.8,
                  (x - 28, 309, x + 28, 441), (x, 375), (56, 132))


def make_obs(px):
    p = player(px)
    return Observation(
        frame_index=0, screen=(1067, 600), player=p,
        entities={EntityRole.PLAYER: (p,)},
        signals={},
    )


class Ctx:
    def __init__(self, obs):
        self.obs = obs
        self.state = "playing"


print()
print("=" * 78)
print("一、端到端：角色卡住不动 -> 执行器自动重按键")
print("=" * 78)
clock = Clock()
rec = Rec(clock)
movement = MovementController(
    rec, now=clock,
    stall_pixels=config.combat.stall_pixels,
    stall_frames=config.combat.stall_frames,
    kick_cooldown=config.combat.kick_cooldown,
)
movement.set_keys({
    Direction.LEFT: "left", Direction.RIGHT: "right",
    Direction.UP: "up", Direction.DOWN: "down",
})
queue = AbilityQueue(keymap.abilities, rec, clock=clock)
combat = CombatHandler(
    settings=config.combat, controller=rec, queue=queue,
    attack_key=keymap.attack, logger=Log(), clock=clock,
)
executor = ActionExecutor(
    controller=rec, movement=movement, combat=combat, ability_queue=queue,
    keymap=keymap, window=Win(), logger=Log(),
)

# 策略要求一直往右跑
obs = make_obs(500)
executor.bind(Ctx(obs))
executor.execute([Move(Direction.RIGHT)])
base_downs = rec.downs

# 角色位置一直不变（完全卡住）
for frame in range(30):
    executor.bind(Ctx(make_obs(500)))
    executor.execute([Move(Direction.RIGHT)])
    executor.update()
    clock.t += 1 / 30

kicks = rec.downs - base_downs
print(f"  30 帧（1 秒）角色完全不动，重按 {kicks} 次")
print(f"  movement.kick_count() = {movement.kick_count()}")
assert kicks > 0, "角色卡住时应自动重按"
print("  → 自动重按生效")

print()
print("=" * 78)
print("二、角色正常跑动 -> 不额外按键")
print("=" * 78)
clock = Clock()
rec = Rec(clock)
movement = MovementController(rec, now=clock)
movement.set_keys({
    Direction.LEFT: "left", Direction.RIGHT: "right",
    Direction.UP: "up", Direction.DOWN: "down",
})
queue = AbilityQueue(keymap.abilities, rec, clock=clock)
combat = CombatHandler(
    settings=config.combat, controller=rec, queue=queue,
    attack_key=keymap.attack, logger=Log(), clock=clock,
)
executor = ActionExecutor(
    controller=rec, movement=movement, combat=combat, ability_queue=queue,
    keymap=keymap, window=Win(), logger=Log(),
)
px = 500
executor.bind(Ctx(make_obs(px)))
executor.execute([Move(Direction.RIGHT)])
base_downs = rec.downs
for frame in range(30):
    px += 12
    executor.bind(Ctx(make_obs(px)))
    executor.execute([Move(Direction.RIGHT)])
    executor.update()
    clock.t += 1 / 30
extra = rec.downs - base_downs
print(f"  30 帧正常跑动，额外按下 {extra} 次")
assert extra == 0, f"正常跑动不该重按，实际 {extra}"
print("  → 正常跑动不干预")

print()
print("=" * 78)
print("三、战斗场景：技能演出卡住角色时也会重按")
print("=" * 78)
clock = Clock()
rec = Rec(clock)
movement = MovementController(rec, now=clock)
movement.set_keys({
    Direction.LEFT: "left", Direction.RIGHT: "right",
    Direction.UP: "up", Direction.DOWN: "down",
})
queue = AbilityQueue(keymap.abilities, rec, clock=clock)
combat = CombatHandler(
    settings=config.combat, controller=rec, queue=queue,
    attack_key=keymap.attack, logger=Log(), clock=clock,
)
executor = ActionExecutor(
    controller=rec, movement=movement, combat=combat, ability_queue=queue,
    keymap=keymap, window=Win(), logger=Log(),
)

# 制造演出锁
queue.use_next(1)
assert queue.busy()
base_downs = rec.downs
for frame in range(30):
    executor.bind(Ctx(make_obs(500)))
    executor.execute([Move(Direction.RIGHT)])
    executor.update()
    clock.t += 1 / 30
kicks = rec.downs - base_downs
print(f"  演出期间一直按住右键、角色没动，重按 {rec.downs - base_downs} 次")
assert kicks > 0, "演出后摇卡住也应重按让它跑起来"
print("  → 演出期间卡住也会重按")

print()
print("全部通过")
