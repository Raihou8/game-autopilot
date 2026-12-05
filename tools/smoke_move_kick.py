"""验证核心诉求：角色按了方向键却没跑起来时，会自动重新按键。

用户原话：「判断角色有没有跑起来啊，没有跑起来就按两下右键跑」。

DNF 里角色处于技能后摇、被击退、贴墙时，按住方向键经常不立刻起步，
必须重新按一下才会跑。原来的 MovementController 只管发键，
完全不检查角色是否真的移动了。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(r"H:\AI\game-autopilot")
sys.path.insert(0, str(ROOT / "src"))

from game_autopilot.core.controls.movement import MovementController  # noqa: E402
from game_autopilot.core.types import Direction  # noqa: E402


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class Rec:
    """记录按键事件，用来数「重新按了几次」。"""

    def __init__(self):
        self.events = []

    def key_down(self, key):
        self.events.append(("down", key))

    def key_up(self, key):
        self.events.append(("up", key))


def build(stall_frames=4, kick_cooldown=0.35):
    clock = Clock()
    rec = Rec()
    movement = MovementController(
        rec,
        now=clock,
        stall_pixels=4.0,
        stall_frames=stall_frames,
        kick_cooldown=kick_cooldown,
    )
    movement.set_keys({
        Direction.LEFT: "left", Direction.RIGHT: "right",
        Direction.UP: "up", Direction.DOWN: "down",
    })
    return clock, rec, movement


print("=" * 78)
print("一、核心：按着右键但角色不动 -> 自动重新按键")
print("=" * 78)
clock, rec, movement = build(stall_frames=4)
movement.hold(Direction.RIGHT)
print(f"  按住右键后事件: {rec.events}")
base_downs = sum(1 for e in rec.events if e[0] == "down")

# 角色一直停在同一个位置（模拟贴墙/后摇锁住）
for frame in range(20):
    movement.observe((500, 300))
    movement.update()
    clock.t += 1 / 30

kicks = sum(1 for e in rec.events if e[0] == "down") - base_downs
print(f"  20 帧原地不动，额外重新按下 {kicks} 次")
print(f"  kick_count() = {movement.kick_count()}")
assert kicks > 0, "角色没跑起来时必须重新按键"
print("  → 检测到没动，重新按键了")

print()
print("=" * 78)
print("二、角色正常跑动时不该乱按键")
print("=" * 78)
clock, rec, movement = build(stall_frames=4)
movement.hold(Direction.RIGHT)
base_events = len(rec.events)

x = 500
for frame in range(20):
    x += 12                      # 每帧右移 12px，正常跑动
    movement.observe((x, 300))
    movement.update()
    clock.t += 1 / 30

extra = len(rec.events) - base_events
print(f"  20 帧正常跑动，额外事件 {extra} 个")
assert extra == 0, f"正常跑动不该额外按键，实际 {extra} 个"
print("  → 正常跑动不干预")

print()
print("=" * 78)
print("三、恢复跑动后重新计数（不会累积误判）")
print("=" * 78)
clock, rec, movement = build(stall_frames=4)
movement.hold(Direction.RIGHT)
# 先卡 3 帧（不到阈值 4）
for _ in range(3):
    movement.observe((500, 300))
    clock.t += 1 / 30
assert movement.kick_count() == 0, "没到阈值不该重按"
# 然后动了 1 帧 -> 计数应清零
movement.observe((520, 300))
clock.t += 1 / 30
# 再卡 3 帧，仍不该触发
for _ in range(3):
    movement.observe((520, 300))
    clock.t += 1 / 30
print(f"  卡3帧->动1帧->再卡3帧，kick_count={movement.kick_count()}")
assert movement.kick_count() == 0, "中间动过之后计数应清零，不该触发重按"
print("  → 计数正确清零")

print()
print("=" * 78)
print("四、重新按键有冷却，不会每帧狂按")
print("=" * 78)
clock, rec, movement = build(stall_frames=2, kick_cooldown=0.5)
movement.hold(Direction.RIGHT)
for frame in range(30):        # 1 秒
    movement.observe((500, 300))
    movement.update()
    clock.t += 1 / 30
kicks = movement.kick_count()
print(f"  1 秒内持续卡住，重按 {kicks} 次（冷却 0.5s）")
assert 1 <= kicks <= 4, f"重按次数应受冷却限制，实际 {kicks}"
print("  → 有冷却，不会狂按")

print()
print("=" * 78)
print("五、没有按方向键时不该重按（避免无意义输入）")
print("=" * 78)
clock, rec, movement = build(stall_frames=2)
# 不按任何键
for frame in range(20):
    movement.observe((500, 300))
    movement.update()
    clock.t += 1 / 30
print(f"  没按键、角色不动，kick_count={movement.kick_count()}")
assert movement.kick_count() == 0, "没按键时不该重按"
print("  → 没按键时完全不干预")

print()
print("=" * 78)
print("六、角色漏检时不做判断（避免误判为卡住）")
print("=" * 78)
clock, rec, movement = build(stall_frames=2)
movement.hold(Direction.RIGHT)
for frame in range(20):
    movement.observe(None)     # 角色没检出
    movement.update()
    clock.t += 1 / 30
print(f"  角色漏检 20 帧，kick_count={movement.kick_count()}")
assert movement.kick_count() == 0, "漏检时无法判断是否移动，不该重按"
print("  → 漏检时跳过判断")

print()
print("=" * 78)
print("七、斜向卡住时两个方向都会重新按")
print("=" * 78)
clock, rec, movement = build(stall_frames=3)
movement.hold(Direction.RIGHT)
movement.hold(Direction.UP)
base_downs = sum(1 for e in rec.events if e[0] == "down")
for frame in range(20):
    movement.observe((500, 300))
    movement.update()
    clock.t += 1 / 30
extra_downs = sum(1 for e in rec.events if e[0] == "down") - base_downs
print(f"  斜向卡住，额外按下 {extra_downs} 次")
assert extra_downs >= 2, f"斜向应两个方向都重按，实际 {extra_downs}"
held = movement.held_directions()
print(f"  重按后按住的方向 = {sorted(d.value for d in held)}")
assert held == {Direction.RIGHT, Direction.UP}, f"方向应保持不变，实际 {held}"
print("  → 斜向重按且方向不丢")

print()
print("全部通过")
