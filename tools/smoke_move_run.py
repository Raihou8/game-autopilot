"""验证修复后角色是「持续按住跑」而不是「按一下就松慢慢走」。

DNF 机制：按住方向键，角色从走路加速到跑步（约 0.4~0.6s）。
一旦 key_up，速度归零，再按又要从走路起步。

修复前：
  - 攻击时发 [Stop(), Attack()]，松掉方向键
  - 靠近时用 Move(dir, distance) -> step() 定时松键
修复后：
  - 攻击时不发 Stop（边跑边打）
  - 靠近持续按住，何时停由策略每帧判断
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(r"H:\AI\game-autopilot")
sys.path.insert(0, str(ROOT / "src"))

from game_autopilot.app.config_loader import load_config, project_root  # noqa: E402
from game_autopilot.core.actions import Attack, Move, Stop  # noqa: E402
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


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class Rec:
    def __init__(self, clock):
        self.clock = clock
        self.events = []

    def key_down(self, key):
        self.events.append((round(self.clock(), 4), "down", key))

    def key_up(self, key):
        self.events.append((round(self.clock(), 4), "up", key))

    def key_press(self, key, duration=0.1):
        self.events.append((round(self.clock(), 4), "press", key))

    def release_all_inputs(self):
        pass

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


def player(x):
    return Entity("player", EntityRole.PLAYER, 0.8,
                  (x - 28, 309, x + 28, 441), (x, 375), (56, 132))


def enemy(x, label="monster"):
    half = 180 if label == "boss" else 30
    return Entity(label, EntityRole.ENEMY, 0.8,
                  (x - half, 375 - half, x + half, 375 + half),
                  (x, 375), (half * 2, half * 2))


def make_obs(px, ex, label="monster"):
    p = player(px)
    e = enemy(ex, label)
    return Observation(
        frame_index=0, screen=(1067, 600), player=p,
        entities={EntityRole.PLAYER: (p,), EntityRole.ENEMY: (e,)},
        signals={"enemies": True, "enemies_visible": True},
    )


def build():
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
    session = type("S", (), {
        "switch_requested": False, "entry_required": False,
        "fatigue_exhausted": False, "can_switch": True,
        "should_rotate": lambda self: False,
    })()
    policy = AbyssPolicy(config, combat, session, Log())
    policy.on_run_start()
    return clock, rec, movement, queue, combat, executor, policy


def hold_segments(events, end_time=None):
    """把按键事件切成每一段「按住」的时长。未松开的一段算到 end_time。"""
    segs = []
    down_at = {}
    last_t = 0.0
    for t, kind, key in events:
        last_t = max(last_t, t)
        if kind == "down":
            down_at[key] = t
        elif kind == "up" and key in down_at:
            segs.append((key, round(t - down_at.pop(key), 3)))
    # 末尾仍按住的方向键：算到 end_time（没有就到最后事件时间）
    end = end_time if end_time is not None else last_t
    for key, started in down_at.items():
        segs.append((key, round(end - started, 3)))
    return segs


class Ctx:
    def __init__(self, obs):
        self.obs = obs
        self.state = "combat"


print("=" * 78)
print("一、靠近时持续按住（不再定时松键走慢步）")
print("=" * 78)
clock, rec, movement, queue, combat, executor, policy = build()
px, ex = 300.0, 1000.0
frame_dt = 1 / 30
speed = 350.0
base = len(rec.events)
# 角色真实移动，策略每帧重新决策
for frame in range(60):
    obs = make_obs(px, ex)
    executor.bind(Ctx(obs))
    actions = policy._combat_actions(obs)
    executor.execute(actions)
    executor.update()
    clock.t += frame_dt
    for d in movement.held_directions():
        if d == Direction.RIGHT:
            px = min(1050, px + speed * frame_dt)
        elif d == Direction.LEFT:
            px = max(10, px - speed * frame_dt)

segs = hold_segments(rec.events[base:], end_time=clock.t)
move_segs = [(k, s) for k, s in segs if k in ("left", "right", "up", "down")]
print(f"  2 秒内的方向键按住段: {move_segs[:6]}")
if move_segs:
    longest = max(s for _, s in move_segs)
    print(f"  最长持续按住 = {longest}s")
    assert longest >= 0.8, (
        f"应持续按住才能跑起来，最长只有 {longest}s（<0.8s 只能走）"
    )
print("  → 持续按住，能加速到跑步")

print()
print("=" * 78)
print("二、攻击时不发 Stop（不松方向键，边跑边打）")
print("=" * 78)
clock, rec, movement, queue, combat, executor, policy = build()
# 角色已在攻击范围内
obs = make_obs(500, 620)
policy._combat_actions(obs)      # 先确立朝向
policy._combat_actions(obs)
actions = policy._combat_actions(obs)
kinds = [type(a).__name__ for a in actions]
print(f"  范围内动作 = {kinds}")
assert not any(isinstance(a, Stop) for a in actions), (
    f"攻击时不该发 Stop（会松掉方向键导致走路）：{kinds}"
)
assert any(isinstance(a, Attack) for a in actions), "应该有攻击"
print("  → 只攻击，不松键")

print()
print("=" * 78)
print("三、完整战斗：方向键按住不被频繁打断")
print("=" * 78)
clock, rec, movement, queue, combat, executor, policy = build()
px, ex = 200.0, 820.0
frame_dt = 1 / 30
speed = 350.0
for frame in range(150):
    obs = make_obs(px, ex)
    executor.bind(Ctx(obs))
    actions = policy._combat_actions(obs)
    executor.execute(actions)
    executor.update()
    clock.t += frame_dt
    for d in movement.held_directions():
        if d == Direction.RIGHT:
            px = min(1050, px + speed * frame_dt)
        elif d == Direction.LEFT:
            px = max(10, px - speed * frame_dt)

segs = hold_segments(rec.events)
right_segs = [s for k, s in segs if k == "right"]
print(f"  右键按住段数 = {len(right_segs)}")
print(f"  每段时长 = {right_segs[:10]}")
if right_segs:
    longest = max(right_segs)
    print(f"  最长按住 = {longest}s")
    assert longest >= 0.8, (
        f"整场战斗里方向键应能持续按住 >=0.8s，实际最长 {longest}s"
    )
print("  → 战斗中能维持跑步")

print()
print("=" * 78)
print("四、判定：按住时长分布（<0.3s = 走路，>=0.8s = 跑起来）")
print("=" * 78)
walk = sum(1 for _, s in segs if s < 0.3)
run = sum(1 for _, s in segs if s >= 0.8)
print(f"  总按住段: {len(segs)}")
print(f"  走路段(<0.3s): {walk}")
print(f"  ���步段(>=0.8s): {run}")
assert run > 0, "应至少有能跑起来的按住段"
print(f"  → 跑动段占 {run}/{len(segs)}")

print()
print("全部通过")
