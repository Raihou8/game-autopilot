"""验证：放完长演出技能后，角色能立刻继续跑位/追击，不会僵在原地。

用户反馈：「放了演出时间长的技能还是没有跑起来」。

两个独立原因，都已修：
1. 演出期间若已在攻击范围内，_hold_direction 返回 None，策略发 Stop ——
   Stop 会松掉所有方向键，演出一结束角色是静止的，得重新起步。
   现在改为返回空动作列表，按键状态原样保持。
2. 技能全在冷却时，_in_range 分支仍然返回 [Stop(), Attack()]，
   角色就干站着等冷却。现在会在冷却期继续跑位（追击移动的 Boss）。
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
        self.held = set()
        self.events = []

    def key_down(self, key):
        self.held.add(key)
        self.events.append((round(self.clock(), 4), "down", key))

    def key_up(self, key):
        self.held.discard(key)
        self.events.append((round(self.clock(), 4), "up", key))

    def key_press(self, key, duration=0.1):
        self.events.append((round(self.clock(), 4), "press", key))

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


def player(x):
    return Entity("player", EntityRole.PLAYER, 0.8,
                  (x - 28, 309, x + 28, 441), (x, 375), (56, 132))


def boss(x):
    return Entity("boss", EntityRole.ENEMY, 0.8,
                  (x - 180, 128, x + 180, 446), (x, 287), (360, 318))


def make_obs(px, bx):
    p = player(px)
    e = boss(bx)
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


class Ctx:
    def __init__(self, obs):
        self.obs = obs
        self.state = "combat"


def settle(policy, obs):
    policy._combat_actions(obs)
    return policy._combat_actions(obs)


print("=" * 78)
print("一、核心回归：演出期间已够得着，不能发 Stop（不能松键）")
print("=" * 78)
clock, rec, movement, queue, combat, executor, policy = build()
obs = make_obs(713, 500)     # gap = +33，已在攻击范围
settle(policy, obs)
queue.use_next(1)
assert queue.busy()
actions = policy._combat_actions(obs)
kinds = [type(a).__name__ for a in actions]
print(f"  演出中、gap=+33 -> 动作 {kinds}")
assert not any(isinstance(a, Stop) for a in actions), (
    f"演出期间不该发 Stop（会松掉方向键导致演出一结束角色静止）：{kinds}"
)
print("  → 不发 Stop，按键状态保持不变")

print()
print("=" * 78)
print("二、演出一结束，角色能立刻接上跑动")
print("=" * 78)
# 角色还没到位时放技能：演出期间应保持按住，演出结束继续跑
clock, rec, movement, queue, combat, executor, policy = build()
obs_far = make_obs(1000, 500)      # gap = +320，够不着
settle(policy, obs_far)
queue.use_next(1)
assert queue.busy()
during = policy._combat_actions(obs_far)
print(f"  演出中（够不着）-> {[type(a).__name__ for a in during]}")
assert any(isinstance(a, Move) for a in during), "演出中应保持朝目标跑"

# 把时钟推到演出结束
clock.t += 10.0
queue.update()
assert not queue.busy(), "演出应已结束"
after = policy._combat_actions(obs_far)
kinds = [type(a).__name__ for a in after]
print(f"  演出一结束 -> {kinds}")
assert any(isinstance(a, Move) for a in after), (
    f"演出结束应立刻继续跑，实际 {kinds}"
)
print("  → 演出结束立即接上移动，无停滞")

print()
print("=" * 78)
print("三、技能全在冷却时继续跑位（不干站着等冷却）")
print("=" * 78)
clock, rec, movement, queue, combat, executor, policy = build()
# 把角色放在攻击范围内但偏离最优位置：gap=+140（仍在 150 内）
obs = make_obs(820, 500)
settle(policy, obs)
print(f"  技能就绪数 = {combat.ready_count()}")

# 把所有技能打进冷却
clock.t = 1.0
for runtime in queue._abilities:
    runtime.last_used = 0.0
clock.t = 2.0
print(f"  手动清空技能后 就绪数 = {combat.ready_count()}")
assert combat.ready_count() == 0, "应全部在冷却"

actions = policy._combat_actions(obs)
kinds = [type(a).__name__ for a in actions]
print(f"  gap=+140、技能全冷却 -> {kinds}")
assert any(isinstance(a, Move) for a in actions), (
    f"技能全冷却时应继续跑位，实际 {kinds}（修复前会干站着）"
)
print("  → 继续跑位，不再僵在原地")

print()
print("=" * 78)
print("四、冷却跑位不抖：位置合适时不乱动")
print("=" * 78)
clock, rec, movement, queue, combat, executor, policy = build()
obs = make_obs(700, 500)     # gap = +20，在死区 40 内
settle(policy, obs)
clock.t = 1.0
for runtime in queue._abilities:
    runtime.last_used = 0.0
clock.t = 2.0
actions = policy._combat_actions(obs)
kinds = [type(a).__name__ for a in actions]
print(f"  gap=+20（在死区 40 内）、技能全冷却 -> {kinds}")
assert not any(isinstance(a, Move) for a in actions), (
    f"位置已合适不该乱走，实际 {kinds}"
)
assert any(isinstance(a, Attack) for a in actions), "应继续普攻输出"
print("  → 位置合适时保持输出，不乱抖")

print()
print("=" * 78)
print("五、端到端：整场战斗里方向键被按住的时长占比")
print("=" * 78)
clock, rec, movement, queue, combat, executor, policy = build()
boss_x = 500.0
px = 1000.0
frame_dt = 1 / 30
speed = 350.0
jitter = [0, 1, -1, 2, -2, 1, 0, -1, 2, -2]
held_frames = 0
total = 0
for frame in range(200):
    jx = jitter[frame % len(jitter)]
    obs = make_obs(px, boss_x + jx)
    executor.bind(Ctx(obs))
    actions = policy._combat_actions(obs)
    if movement.held_directions():
        held_frames += 1
    total += 1
    executor.execute(actions)
    executor.update()
    clock.t += frame_dt
    for d in movement.held_directions():
        if d == Direction.RIGHT:
            px = min(1050, px + speed * frame_dt)
        elif d == Direction.LEFT:
            px = max(10, px - speed * frame_dt)

print(f"  200 帧里方向键处于按住状态的帧数 = {held_frames} ({held_frames/total*100:.0f}%)")
print(f"  角色最终 x={px:.0f}，Boss x={boss_x:.0f}（半宽 180）")
assert held_frames > 0, "整场战斗方向键一次都没按住，说明角色跑不起来"
# 应跑到攻击范围内即可（Boss 右边缘 = 500+180 = 680，attack_range=150）
edge_gap_final = px - (boss_x + 180)
print(f"  最终边缘间距 = {edge_gap_final:.0f}px（attack_range={config.combat.attack_range}）")
assert edge_gap_final <= config.combat.attack_range, (
    f"角色应跑到攻击范围内，实际间距 {edge_gap_final:.0f}px"
)
print("  → 角色确实跑起来了并进入了攻击范围")

print()
print("=" * 78)
print("六、Boss 向右脱离攻击范围后能追上去")
print("=" * 78)
clock, rec, movement, queue, combat, executor, policy = build()
bx = 700.0
px = 400.0          # 角色在 Boss 左侧，间距 = 700-400-180 = 120（范围内）
frame_dt = 1 / 30
speed = 350.0
follow_frames = 0
# Boss 快速向右远离，角色必须追
for frame in range(150):
    if frame < 40:
        bx += 8.0           # 前 1.3 秒：Boss 右移 320px
    obs = make_obs(px, bx)
    executor.bind(Ctx(obs))
    actions = policy._combat_actions(obs)
    if any(isinstance(a, Move) for a in actions):
        follow_frames += 1
    executor.execute(actions)
    executor.update()
    clock.t += frame_dt
    for d in movement.held_directions():
        if d == Direction.RIGHT:
            px = min(1050, px + speed * frame_dt)
        elif d == Direction.LEFT:
            px = max(10, px - speed * frame_dt)

gap_final = (bx - 180) - px      # Boss 左边缘到角色的距离
print(f"  Boss 冲到 x={bx:.0f}，角色追到 x={px:.0f}")
print(f"  追逐期间有 {follow_frames} 帧在下发移动")
print(f"  Boss 左边缘到角色 = {gap_final:.0f}px（attack_range={config.combat.attack_range}）")
assert follow_frames > 0, "Boss 脱离后角色必须追"
assert abs(gap_final) <= config.combat.attack_range + 80, (
    f"应追上 Boss，实际间距 {gap_final:.0f}px"
)
print("  → 能追上脱离范围的 Boss")

print()
print("=" * 78)
print("七、技能全冷却后不会再原地空等（会继续跑位）")
print("=" * 78)
clock, rec, movement, queue, combat, executor, policy = build()
obs = make_obs(820, 500)         # gap=+140，范围内但偏离
settle(policy, obs)
# 全部技能打入长期冷却
clock.t = 1.0
for runtime in queue._abilities:
    runtime.last_used = 0.0
    runtime.ability = type(runtime.ability)(
        id=runtime.ability.id,
        keys=runtime.ability.keys,
        cooldown=999.0,
        labels=runtime.ability.labels,
        max_per_trigger=runtime.ability.max_per_trigger,
        cast_time=runtime.ability.cast_time,
    )
clock.t = 2.0
assert combat.ready_count() == 0
actions = policy._combat_actions(obs)
kinds = [type(a).__name__ for a in actions]
print(f"  技能全冷却、gap=+140 -> {kinds}")
assert any(isinstance(a, Move) for a in actions), (
    f"技能全冷却时应继续跑位而不是原地空等，实际 {kinds}"
)
print("  → 冷却期跑位生效")

print()
print("全部通过")
