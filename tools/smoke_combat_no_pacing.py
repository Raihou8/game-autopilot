"""验证不会在 Boss 面前来回走、且技能能在攻击范围内正常放出。

实机问题（用户反馈）：「刷图老是喜欢在 boss 面前走来走去才放技能」。

两个原因，都已修：
1. 停下条件用的是 skill_range(40px)，而攻击范围是 150px ——
   角色明明够得着却不打，一路挤到贴脸，中途边缘间距忽正忽负反复微调。
2. 技能演出期间 `_hold_direction` 无条件朝目标移动，即使已在攻击范围内，
   于是演出期间一直往 Boss 身体里走，演出结束又退回来，来回踱步。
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
ATTACK_RANGE = config.combat.attack_range


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class Rec:
    def __init__(self, clock):
        self.clock = clock
        self.held = set()

    def key_down(self, key):
        self.held.add(key)

    def key_up(self, key):
        self.held.discard(key)

    def key_press(self, key, duration=0.1):
        pass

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


def monster(x, y=375):
    return Entity("monster", EntityRole.ENEMY, 0.8,
                  (x - 30, y - 60, x + 30, y + 60), (x, y), (60, 120))


def make_obs(px, enemy):
    p = player(px)
    return Observation(
        frame_index=0, screen=(1067, 600), player=p,
        entities={EntityRole.PLAYER: (p,), EntityRole.ENEMY: (enemy,)},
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


def settle(policy, obs):
    """吃掉"先转身"那一帧，让后续动作进入稳定战斗状态。"""
    policy._combat_actions(obs)
    return policy._combat_actions(obs)


class Ctx:
    def __init__(self, obs):
        self.obs = obs
        self.state = "combat"


print("=" * 76)
print("一、进入攻击范围就停下出手（不再往 Boss 身上挤）")
print("=" * 76)
clock, rec, movement, queue, combat, executor, policy = build()
# 角色 x=700，Boss x=500 宽 360 -> 边缘间距 = 200-180 = 20
obs = make_obs(700, boss(500))
actions = settle(policy, obs)
kinds = [type(a).__name__ for a in actions]
print(f"  角色 700 / Boss 500（宽360），间距 20px -> {kinds}")
assert any(isinstance(a, Attack) for a in actions), f"够得着就该打，实际 {kinds}"
print("  → 立刻攻击")

print()
print("=" * 76)
print("二、攻击范围边缘（gap≈140）也应出手，不必贴脸")
print("=" * 76)
clock, rec, movement, queue, combat, executor, policy = build()
# 想让 gap=140：px - (500+180) = 140 -> px = 820
obs = make_obs(820, boss(500))
actions = settle(policy, obs)
kinds = [type(a).__name__ for a in actions]
print(f"  角色 820 / Boss 500，边缘间距 140px（attack_range={ATTACK_RANGE}）")
print(f"  动作 {kinds}")
assert any(isinstance(a, Attack) for a in actions), (
    f"140px 在 attack_range 内，应攻击，实际 {kinds}"
)
print("  → 在攻击范围边缘就出手（修复前要挤到 40px 才打）")

print()
print("=" * 76)
print("三、够不着时才靠近")
print("=" * 76)
clock, rec, movement, queue, combat, executor, policy = build()
obs = make_obs(1000, boss(500))
actions = settle(policy, obs)
kinds = [type(a).__name__ for a in actions]
moves = [a for a in actions if isinstance(a, Move)]
print(f"  角色 1000 / Boss 500，间距 320px -> {kinds}")
assert moves and moves[0].direction == Direction.LEFT, f"应向左靠近，实际 {kinds}"
print("  → 朝 Boss 靠近")

print()
print("=" * 76)
print("四、核心回归：技能演出期间已够得着 -> 不许再移动")
print("=" * 76)
clock, rec, movement, queue, combat, executor, policy = build()
obs = make_obs(700, boss(500))   # gap=20，已在范围内
settle(policy, obs)              # 先确立朝向
# 再放一个技能，制造演出状态
queue.use_next(1)
assert queue.busy(), "应处于技能演出中"
actions = policy._combat_actions(obs)
kinds = [type(a).__name__ for a in actions]
print(f"  演出中，间距 20px（已够得着）-> {kinds}")
assert not any(isinstance(a, Move) for a in actions), (
    f"演出期间已够得着却还在移动，会表现为在 Boss 面前来回走：{kinds}"
)
print("  → 原地停住，不踱步")

print()
print("=" * 76)
print("五、演出期间还没到 -> 保持朝目标方向跑（演出一结束就能接上）")
print("=" * 76)
clock, rec, movement, queue, combat, executor, policy = build()
queue.use_next(1)
obs = make_obs(1000, boss(500))   # gap=320，够不着
actions = policy._combat_actions(obs)
moves = [a for a in actions if isinstance(a, Move)]
print(f"  演出中，间距 320px -> {[type(a).__name__ for a in actions]}")
assert moves and moves[0].direction == Direction.LEFT, (
    f"还没到位时应保持朝目标跑，实际 {actions}"
)
print("  → 保持向左，演出结束立刻接上移动")

print()
print("=" * 76)
print("六、技能能在攻击范围内放出（不再要求贴到 40px）")
print("=" * 76)
clock, rec, movement, queue, combat, executor, policy = build()
obs = make_obs(820, boss(500))   # gap=140
executor.bind(Ctx(obs))
before = queue.busy()
combat.attack(obs)
print(f"  gap=140px 时调用 attack() -> busy {before} -> {queue.busy()}")
assert queue.busy(), "在攻击范围内应放出技能（修复前要求 40px 内）"
print("  → 技能正常放出")

print()
print("=" * 76)
print("七、整段战斗中不应出现方向翻转（来回走）")
print("=" * 76)
clock, rec, movement, queue, combat, executor, policy = build()
boss_x = 500.0
px = 900.0
frame_dt = 1 / 30
speed = 350.0
jitter = [0, 1, -1, 2, -2, 1, 0, -1, 2, -2]
dirs = []
for frame in range(150):
    jx = jitter[frame % len(jitter)]
    obs = make_obs(px, boss(500 + jx))
    executor.bind(Ctx(obs))
    actions = policy._combat_actions(obs)
    dx = boss_x - px
    for a in actions:
        if isinstance(a, Move) and abs(dx) <= ATTACK_RANGE + 180:
            dirs.append(a.direction.value)
    executor.execute(actions)
    executor.update()
    clock.t += frame_dt
    for d in movement.held_directions():
        if d.value == "right":
            px = min(1050, px + speed * frame_dt)
        elif d.value == "left":
            px = max(10, px - speed * frame_dt)

flips = sum(1 for i in range(1, len(dirs)) if dirs[i] != dirs[i - 1])
print(f"  近身后的移动方向: {dirs}")
print(f"  方向翻转次数 = {flips}")
assert flips == 0, f"近身后不应来回改变方向，实际翻转 {flips} 次"
print("  → 进入范围内就稳定出手，不再踱步")

print()
print("=" * 76)
print("八、小怪（monster）同样不受影响")
print("=" * 76)
clock, rec, movement, queue, combat, executor, policy = build()
obs = make_obs(700, monster(780))   # 小怪在右侧，间距 20
settle(policy, obs)
actions = policy._combat_actions(obs)
kinds = [type(a).__name__ for a in actions]
print(f"  角色 700 / 小怪 780 -> {kinds}")
assert any(isinstance(a, Attack) for a in actions), f"应攻击，实际 {kinds}"
print("  → 小怪战斗正常")

print()
print("全部通过")
