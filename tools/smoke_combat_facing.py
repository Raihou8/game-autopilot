"""验证战斗前会转身：怪物在角色身后时，先 Turn 再 Attack。

背景：DNF 的普攻和技能都朝角色**当前朝向**释放。推进时角色一直朝右，
若怪物在左侧/身后而策略只判断距离就直接 Attack，技能会全部打空 ——
实机表现就是「对着空气放技能」。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(r"H:\AI\game-autopilot")
sys.path.insert(0, str(ROOT / "src"))

from game_autopilot.core.actions import Attack, Stop, Turn  # noqa: E402
from game_autopilot.core.observation import (  # noqa: E402
    Entity,
    EntityRole,
    Observation,
)
from game_autopilot.core.types import Direction  # noqa: E402
from game_autopilot.games.dnf.config import DnfConfig  # noqa: E402
from game_autopilot.games.dnf.policies.abyss import AbyssPolicy  # noqa: E402


class _Settings:
    attack_range = 150
    attack_vertical_range = 80
    skill_range = 40
    ability_labels = {"monster": 1, "boss": 2}
    trigger_interval = 1.0
    attack_interval = 0.15


class _Combat:
    def __init__(self):
        self._settings = _Settings()

    def get_attack_range(self):
        return 150

    def get_vertical_range(self):
        return 80

    def get_engagement_range(self, label, attack_range):
        return attack_range


class _Session:
    switch_requested = False
    entry_required = False
    fatigue_exhausted = False
    can_switch = True

    def should_rotate(self):
        return False


class _Log:
    def info(self, *a, **k):
        pass

    def warning(self, *a, **k):
        pass


def make_player(x=500, y=400):
    return Entity(
        label="player",
        role=EntityRole.PLAYER,
        confidence=0.9,
        bbox=(x - 19, y - 33, x + 19, y + 33),
        center=(x, y),
        size=(38, 66),
    )


def make_enemy(x, y=400, label="monster"):
    return Entity(
        label=label,
        role=EntityRole.ENEMY,
        confidence=0.9,
        bbox=(x - 30, y - 30, x + 30, y + 30),
        center=(x, y),
        size=(60, 60),
    )


def obs_with(player, enemy):
    return Observation(
        frame_index=0,
        screen=(1067, 600),
        player=player,
        entities={
            EntityRole.PLAYER: (player,),
            EntityRole.ENEMY: (enemy,),
        },
        ui=frozenset(),
        signals={"enemies": True, "enemies_visible": True},
    )


def new_policy():
    config = DnfConfig.model_validate({})
    policy = AbyssPolicy(config, _Combat(), _Session(), _Log())
    policy.on_enter_state("combat", None)
    return policy


def kinds(actions):
    return [type(a).__name__ for a in actions]


player = make_player()

print("=" * 70)
print("一、怪物在角色右侧：第一次应转身向右")
print("=" * 70)
policy = new_policy()
policy._facing = None
enemy = make_enemy(600)
first = policy._combat_actions(obs_with(player, enemy))
print(f"  动作：{first}")
assert any(isinstance(a, Turn) for a in first), "首次遇到右侧目标应先转向右"
turn = next(a for a in first if isinstance(a, Turn))
assert turn.direction == Direction.RIGHT, f"应向右转，实际 {turn.direction}"
print("  → 转身方向正确")

print()
print("=" * 70)
print("二、转身完成后同一目标应直接攻击（不能反复转身）")
print("=" * 70)
second = policy._combat_actions(obs_with(player, enemy))
print(f"  动作：{second}")
assert kinds(second) == ["Attack"], f"应直接攻击，实际 {kinds(second)}"
print("  → 不会重复转身")

print()
print("=" * 70)
print("三、怪物在角色左侧（身后）：必须转向左")
print("=" * 70)
policy = new_policy()
policy._facing = Direction.RIGHT
enemy = make_enemy(400)
actions = policy._combat_actions(obs_with(player, enemy))
print(f"  动作：{actions}")
turn = next((a for a in actions if isinstance(a, Turn)), None)
assert turn is not None, "目标在身后时必须转身"
assert turn.direction == Direction.LEFT, f"应向左转，实际 {turn.direction}"
print("  → 转身方向正确")

print()
print("=" * 70)
print("四、朝向已正确时不应转身，直接攻击")
print("=" * 70)
policy = new_policy()
policy._facing = Direction.LEFT
actions = policy._combat_actions(obs_with(player, enemy))
print(f"  动作：{actions}")
assert kinds(actions) == ["Attack"], f"朝向左时不该转身，实际 {kinds(actions)}"
print("  → 直接攻击")

print()
print("=" * 70)
print("五、贴脸（横向差距小于死区）不转身：来回转身只会丢帧")
print("=" * 70)
policy = new_policy()
policy._facing = Direction.RIGHT
enemy = make_enemy(515)
actions = policy._combat_actions(obs_with(player, enemy))
print(f"  动作：{actions}")
assert not any(isinstance(a, Turn) for a in actions), "贴脸时不该转身"
print("  → 直接攻击")

print()
print("=" * 70)
print("六、移动会更新朝向：向左边靠近后，_facing 应为左")
print("=" * 70)
policy = new_policy()
policy._facing = Direction.RIGHT
enemy = make_enemy(100, y=400)  # 很远，需要靠近
actions = policy._combat_actions(obs_with(player, enemy))
print(f"  动作：{actions}")
print(f"  _facing = {policy._facing}")
assert policy._facing == Direction.LEFT, f"向左靠近后朝向应为左，实际 {policy._facing}"
print("  → 朝向跟随移动更新")

print()
print("=" * 70)
print("七、Boss 在右、宽体：用中心判朝向，不能被边缘间距骗过")
print("=" * 70)
policy = new_policy()
policy._facing = Direction.LEFT
boss = Entity(
    label="boss",
    role=EntityRole.ENEMY,
    confidence=0.9,
    bbox=(470, 300, 700, 500),
    center=(585, 400),
    size=(230, 200),
)
actions = policy._combat_actions(obs_with(make_player(500, 400), boss))
print(f"  动作：{actions}")
turn = next((a for a in actions if isinstance(a, Turn)), None)
assert turn is not None and turn.direction == Direction.RIGHT, "宽体 Boss 在右时应转向右"
print("  → 按中心判朝向正确")

print()
print("=" * 70)
print("八、reset 后朝向未知，下次战斗会重新判断")
print("=" * 70)
policy = new_policy()
policy._facing = Direction.LEFT
policy.reset()
assert policy._facing is None, "reset 后朝向应清空"
print("  → reset 清空朝向")

print()
print("=" * 70)
print("九、执行层：Turn 真的按下并松开方向键，且不残留按住状态")
print("=" * 70)

from game_autopilot.core.controls.movement import MovementController  # noqa: E402
from game_autopilot.core.execution import ActionExecutor  # noqa: E402


class _FakeController:
    """记录按键事件；不发真实输入。"""

    def __init__(self):
        self.events = []

    def key_press(self, key, duration=0.1):
        self.events.append(("press", key))

    def key_down(self, key):
        self.events.append(("down", key))

    def key_up(self, key):
        self.events.append(("up", key))

    def release_all_inputs(self):
        self.events.append(("release_all", None))


class _FakeWindow:
    def is_foreground(self):
        return True

    def foreground_title(self):
        return "fake"

    def client_screen_rect(self):
        raise AssertionError("转身不该用坐标")

    def click(self, *a, **k):
        raise AssertionError("转身不该点击")


fake = _FakeController()
movement = MovementController(fake)
# 先让角色处于「按住右」的状态，模拟推进中
movement.hold(Direction.RIGHT)
fake.events.clear()

executor = ActionExecutor(
    controller=fake,
    movement=movement,
    combat=None,
    ability_queue=None,
    keymap=None,
    window=_FakeWindow(),
    logger=_Log(),
)
executor.execute([Stop(), Turn(Direction.LEFT)])

print(f"  事件：{fake.events}")
assert ("up", "right") in fake.events, "转身前应先松开原来按住的方向键"
assert ("down", "left") in fake.events, f"应按下左键，实际 {fake.events}"
assert ("up", "left") in fake.events, f"转身后必须松开左键，实际 {fake.events}"
assert movement.held_directions() == frozenset(), (
    f"转身结束后不该残留按住的方向，实际 {movement.held_directions()}"
)
print("  → 先松开旧方向、按下新方向、再松开，无残留")

print()
print("=" * 70)
print("十、tap 不受 run_sleep 下限影响：转身不会变成走路")
print("=" * 70)
from game_autopilot.core.controls.movement import MoveSpeedModel  # noqa: E402

slow = MoveSpeedModel(press_sleep=0.55, run_sleep=0.075, max_hold=1.2)
print(f"  step(1px) 的实际时长 = {slow.hold_duration(1):.3f}s（有 run_sleep 下限）")
assert slow.hold_duration(1) >= slow.run_sleep, "step 有下限是既有行为"

elastic = _FakeController()
move2 = MovementController(elastic, model=slow)
held_at_down = []
orig_down = elastic.key_down


def spy_down(key):
    held_at_down.append(key)
    orig_down(key)


elastic.key_down = spy_down
move2.tap(Direction.LEFT, hold=0.02)
print(f"  tap(hold=0.02) 按下序列 = {held_at_down}")
assert held_at_down == ["left"], f"tap 应只按一次，实际 {held_at_down}"
assert move2.held_directions() == frozenset(), "tap 结束后不该残留按住状态"
print("  → tap 是单次脉冲，不走路也不残留")

print()
print("全部通过")
