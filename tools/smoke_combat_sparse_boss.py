"""验证 Boss 稀疏检出时不会卡死在房间、也不会站着不放技能。

实机问题（logs/autopilot.log 17:01 段）：
- 8 秒观测里 Boss 只在 3 帧被检出（conf 0.80~0.82），其余帧全漏；
- `_update_combat` 要求连续 2 帧才进战斗 → 永远凑不齐，信号一直是 False；
- 状态机停在 playing，而 playing 分支看到敌人只 `return [Stop()]`；
- 角色贴右边缘，推进又被 clamp 拦住 → 站着不动、不放技能，卡在 Boss 房。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(r"H:\AI\game-autopilot")
sys.path.insert(0, str(ROOT / "src"))

from game_autopilot.core.actions import Attack, Move, Turn  # noqa: E402
from game_autopilot.core.observation import Entity, EntityRole, Observation  # noqa: E402
from game_autopilot.games.dnf.config import DnfConfig  # noqa: E402
from game_autopilot.games.dnf.perception import DnfPerception  # noqa: E402
from game_autopilot.games.dnf.policies.abyss import AbyssPolicy  # noqa: E402


class _Combat:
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


def boss_at(x=439, y=286):
    return Entity(
        "boss", EntityRole.ENEMY, 0.82,
        (x - 180, y - 159, x + 180, y + 159), (x, y), (360, 318),
    )


def player_at(x=1040, y=376):
    return Entity(
        "player", EntityRole.PLAYER, 0.75,
        (x - 26, y - 66, x + 26, y + 66), (x, y), (52, 132),
    )


def obs_with_enemy(enemy=True):
    p = player_at()
    entities = {EntityRole.PLAYER: (p,)}
    if enemy:
        entities[EntityRole.ENEMY] = (boss_at(),)
    return Observation(
        frame_index=0, screen=(1067, 600), player=p, entities=entities,
        signals={"enemies": enemy, "enemies_visible": enemy},
    )


print("=" * 74)
print("一、战斗进入：稀疏检出也要判定为战斗中（旧实现永远 False）")
print("=" * 74)

cfg = DnfConfig.model_validate({})
print(f"  enter_frames={cfg.combat.enter_frames}  exit_frames={cfg.combat.exit_frames}")

perception = DnfPerception(detector=None, config=cfg, fps=30)
perception.reset()

# 模拟实机：30fps 下每 10 帧才检出 1 帧 Boss
results = []
for frame in range(60):
    now = frame / 30.0
    detected = (frame % 10 == 0)      # 每 10 帧检出 1 帧
    results.append(perception._update_combat(1 if detected else 0, now))

entered = sum(1 for r in results if r)
print(f"  60 帧里判定'战斗中'的帧数 = {entered} / 60")
assert entered > 30, (
    f"稀疏检出下应该大部分时间算在战斗中，实际只有 {entered}/60 帧"
)
print("  → 稀疏检出能稳定维持战斗状态")

print()
print("=" * 74)
print("二、战斗退出：敌人真的消失足够久才退出")
print("=" * 74)
perception = DnfPerception(detector=None, config=cfg, fps=30)
perception.reset()
perception._update_combat(1, 0.0)
assert perception._present, "检出敌人后应进入战斗"

# 持续没有敌人：exit_frames=8 帧 ≈ 0.27s，之后应退出
exited_at = None
for frame in range(1, 60):
    now = frame / 30.0
    present = perception._update_combat(0, now)
    if not present and exited_at is None:
        exited_at = now
print(f"  敌人消失后 {exited_at:.2f}s 退出战斗")
assert exited_at is not None, "敌人持续消失应退出战斗"
assert 0.1 <= exited_at <= 0.6, f"退出时间应接近 exit_frames，实际 {exited_at:.2f}s"
print("  → 退出时机正确")

print()
print("=" * 74)
print("三、核心回归：playing 状态下有敌人时必须战斗，不能只站着")
print("=" * 74)

policy = AbyssPolicy(cfg, _Combat(), _Session(), _Log())
policy.on_run_start()

# 复刻实机：状态机还没进 combat（playing），但画面上检出了 Boss
obs = obs_with_enemy(True)
actions = policy._combat_actions(obs)
kinds = [type(a).__name__ for a in actions]
print(f"  playing + 检出 Boss → 动作 {kinds}")
assert kinds != ["Stop"], (
    f"有敌人时不能只 Stop（旧实现就是这样卡死的），实际 {kinds}"
)
assert any(
    isinstance(a, (Attack, Move, Turn)) for a in actions
), f"应该进攻/靠近/转身，实际 {kinds}"
print("  → 会主动进攻或靠近，不会站着不动")

print()
print("=" * 74)
print("四、Boss 在远处左侧时应该靠近（角色贴右边缘的实机局面）")
print("=" * 74)
policy = AbyssPolicy(cfg, _Combat(), _Session(), _Log())
actions = policy._combat_actions(obs_with_enemy(True))
moves = [a for a in actions if isinstance(a, Move)]
print(f"  动作={[type(a).__name__ for a in actions]}")
assert moves, "Boss 在 600px 外应该移动靠近"
assert moves[0].direction.value == "left", (
    f"Boss 在左侧应往左靠近，实际 {moves[0].direction.value}"
)
print(f"  → 往 {moves[0].direction.value} 靠近 Boss")

print()
print("=" * 74)
print("五、贴右边缘但 Boss 在左：不能被边缘 clamp 困住")
print("=" * 74)
policy = AbyssPolicy(cfg, _Combat(), _Session(), _Log())
# 角色在 x=1040（贴右边缘），Boss 在左侧
for _ in range(5):
    actions = policy._combat_actions(obs_with_enemy(True))
kinds = [type(a).__name__ for a in actions]
print(f"  连续 5 次动作 = {kinds}（clamp 只拦朝边缘方向，往左应放行）")
assert any(isinstance(a, Move) for a in actions), (
    f"往左远离边缘不该被拦，实际 {kinds}"
)
print("  → 往左不受右边缘限制")

print()
print("全部通过")
