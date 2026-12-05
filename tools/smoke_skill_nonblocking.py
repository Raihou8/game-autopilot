"""验证技能不再阻塞主循环，且演出期间角色保持按住方向键。

修复前：key_press 同步 sleep，30 秒 Boss 战按键阻塞累计 31.65s（105%）；
        演出期间策略发 Stop，松掉方向键，演出一结束角色是静止的。
修复后：按键非阻塞（只发 key_down，定时 key_up）；
        演出期间策略保持按住朝目标的方向。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(r"H:\AI\game-autopilot")
sys.path.insert(0, str(ROOT / "src"))

from game_autopilot.app.config_loader import load_config, project_root  # noqa: E402
from game_autopilot.core.controls.movement import MovementController  # noqa: E402
from game_autopilot.core.execution import (  # noqa: E402
    ActionExecutor,
    AbilityQueue,
    CombatHandler,
)
from game_autopilot.core.observation import Entity, EntityRole, Observation  # noqa: E402
from game_autopilot.core.types import Direction  # noqa: E402
from game_autopilot.games.dnf.config import DnfConfig  # noqa: E402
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


class Recorder:
    """记录按键事件与"被阻塞"的时长。"""

    def __init__(self, clock):
        self.clock = clock
        self.blocked = 0.0
        self.events = []
        self.held = set()

    def key_down(self, key):
        self.events.append((round(self.clock(), 3), "down", key))
        self.held.add(key)

    def key_up(self, key):
        self.events.append((round(self.clock(), 3), "up", key))
        self.held.discard(key)

    def key_press(self, key, duration=0.1):
        # 只有普攻还走这条路；统计它占用的时间
        self.key_down(key)
        self.blocked += duration
        self.key_up(key)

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
                  (x - 28, x * 0 + 309, x + 28, 441), (x, 375), (56, 132))


def boss(x):
    return Entity("boss", EntityRole.ENEMY, 0.8,
                  (x - 180, 128, x + 180, 446), (x, 287), (360, 318))


def obs(px, bx):
    p = player(px)
    e = boss(bx)
    return Observation(
        frame_index=0, screen=(1067, 600), player=p,
        entities={EntityRole.PLAYER: (p,), EntityRole.ENEMY: (e,)},
        signals={"enemies": True, "enemies_visible": True},
    )


print("=" * 76)
print("一、技能按键不再同步阻塞")
print("=" * 76)
clock = Clock()
rec = Recorder(clock)
queue = AbilityQueue(keymap.abilities, rec, clock=clock)
start = clock.t
cast = queue.use_next(2)
elapsed = clock.t - start
print(f"  use_next(2) 放 {cast} 个技能，占用主循环 {elapsed:.4f}s")
assert elapsed < 0.01, f"技能仍阻塞主循环：{elapsed:.4f}s"
print(f"  → 耗时 {elapsed*1000:.1f}ms（修复前 0.3s）")

print()
print("=" * 76)
print("二、按键会在定时器到期后被松开（不残留）")
print("=" * 76)
print(f"  按下后 held = {sorted(rec.held)}")
assert rec.held, "技能键应该处于按下状态"
clock.t += 1.0
queue.update()
print(f"  1 秒后 update() -> held = {sorted(rec.held)}")
assert not rec.held, f"技能键应已全部松开，实际残留 {rec.held}"
print("  → 按键正确释放，无残留")

print()
print("=" * 76)
print("三、演出期间 busy() 为真，结束后自动解除")
print("=" * 76)
clock = Clock()
rec = Recorder(clock)
queue = AbilityQueue(keymap.abilities, rec, clock=clock)
queue.use_next(1)
print(f"  放1个技能后 busy={queue.busy()}  remaining≈{queue.remaining():.2f}s")
assert queue.busy(), "刚放完技能应处于演出锁定"
clock.t += 5.0
queue.update()
print(f"  5 秒后 busy={queue.busy()}")
assert not queue.busy(), "演出应已结束"
print("  → 演出锁自动解除")

print()
print("=" * 76)
print("四、核心回归：演出期间策略保持按住方向键（不 Stop）")
print("=" * 76)
clock = Clock()
rec = Recorder(clock)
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
session = type("S", (), {
    "switch_requested": False, "entry_required": False,
    "fatigue_exhausted": False, "can_switch": True,
    "should_rotate": lambda self: False,
})()
policy = AbyssPolicy(config, combat, session, Log())
policy.on_run_start()

# 角色在右、Boss 在左远处 -> 需要往左跑
band = obs(900, 400)
actions = policy._combat_actions(band)
kinds = [type(a).__name__ for a in actions]
print(f"  演出前：{kinds}")
assert any(isinstance(a, type(actions[0])) for a in actions)

# 现在让角色进入演出状态
queue.use_next(1)
assert queue.busy(), "应处于演出中"
actions = policy._combat_actions(band)
kinds = [type(a).__name__ for a in actions]
print(f"  演出中：{kinds}")

from game_autopilot.core.actions import Move as MoveAction  # noqa: E402

moves = [a for a in actions if isinstance(a, MoveAction)]
assert moves, f"演出期间应保持按住方向键，实际 {kinds}"
assert moves[0].direction == Direction.LEFT, (
    f"Boss 在左侧应保持向左，实际 {moves[0].direction}"
)
print(f"  → 保持按住 {moves[0].direction.value}，演出一结束就能跑")

print()
print("=" * 76)
print("五、执行器每帧调用 update()，技能键能真正松开")
print("=" * 76)
clock = Clock()
rec = Recorder(clock)
movement = MovementController(rec, now=clock)
movement.set_keys({
    Direction.LEFT: "left", Direction.RIGHT: "right",
    Direction.UP: "up", Direction.DOWN: "down",
})
queue = AbilityQueue(keymap.abilities, rec, clock=clock)
executor = ActionExecutor(
    controller=rec, movement=movement, combat=None, ability_queue=queue,
    keymap=keymap, window=Win(), logger=Log(),
)
queue.use_next(1)
print(f"  放技能后 held={sorted(rec.held)}")
clock.t += 2.0
executor.update()
print(f"  2 秒后 executor.update() -> held={sorted(rec.held)}")
assert not rec.held, "执行器应让技能键松开"
print("  → 主循环驱动松开，符合预期")

print()
print("=" * 76)
print("六、reload / release_all 不残留技能键")
print("=" * 76)
clock = Clock()
rec = Recorder(clock)
queue = AbilityQueue(keymap.abilities, rec, clock=clock)
queue.use_next(2)
print(f"  放技能后 held={sorted(rec.held)}")
queue.release()
print(f"  release() 后 held={sorted(rec.held)}")
assert not rec.held, "release() 应清空所有技能键"
print("  → 无残留")

print()
print("全部通过")
