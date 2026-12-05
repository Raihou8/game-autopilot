"""验证玩家漏检时不会朝反方向跑。

背景：`_blind_actions` 曾经用**屏幕中心**当角色位置来算方向。
角色常在房间边缘被裁切而漏检（实测日志里「未检测到角色」出现 1080 次），
此时假定它在画面正中，目标相对方向会算反 ——
实机表现就是「进小怪房先朝反方向跑几步、按几下 X，重新检出后才回头」。

正确做法：漏检时用「上一帧位置 + 最近移动方向」航位推算。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(r"H:\AI\game-autopilot")
sys.path.insert(0, str(ROOT / "src"))

from game_autopilot.core.actions import Attack, Move, Stop, Turn  # noqa: E402
from game_autopilot.core.observation import Entity, EntityRole, Observation  # noqa: E402
from game_autopilot.core.types import Direction  # noqa: E402
from game_autopilot.games.dnf.config import DnfConfig  # noqa: E402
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


def player_at(x, y=380):
    return Entity(
        "player", EntityRole.PLAYER, 0.9,
        (x - 26, y - 66, x + 26, y + 66), (x, y), (52, 132),
    )


def enemy_at(x, y=380, label="monster"):
    return Entity(
        label, EntityRole.ENEMY, 0.9,
        (x - 20, y - 30, x + 20, y + 30), (x, y), (40, 60),
    )


def obs_seen(px, ex, py=380, ey=380):
    p = player_at(px, py)
    e = enemy_at(ex, ey)
    return Observation(
        frame_index=0, screen=(1067, 600), player=p,
        entities={EntityRole.PLAYER: (p,), EntityRole.ENEMY: (e,)},
        signals={"enemies": True, "enemies_visible": True},
    )


def obs_lost(ex, ey=380):
    """player=None 的观测：模拟被特效/边缘裁切漏检。"""
    e = enemy_at(ex, ey)
    return Observation(
        frame_index=0, screen=(1067, 600), player=None,
        entities={EntityRole.ENEMY: (e,)},
        signals={"enemies": True, "enemies_visible": True},
    )


def new_policy():
    return AbyssPolicy(DnfConfig.model_validate({}), _Combat(), _Session(), _Log())


def first_dir(actions):
    for action in actions:
        if isinstance(action, Move):
            return action.direction
    return None


def kinds(actions):
    return [type(a).__name__ for a in actions]


CENTER = 1067 // 2

print("=" * 74)
print("一、核心回归：角色在左侧、怪物在右侧，角色漏检时不能往左跑")
print("=" * 74)
# 角色在 x=250（房间左侧），怪物在 x=450（它右边）。
# 旧实现用屏幕中心 533 算：dx = 450 - 533 = -83 < 0 -> 往左（错）。
# 正确：基于 x≈250 推算，dx = 450 - 250 = +200 -> 往右。
policy = new_policy()
first_view = obs_seen(250, 450)          # 先看到一次，建立位置记忆
policy._combat_actions(first_view)
assert policy._est_player is not None, "见过角色后应记住位置"

actions = policy._combat_actions(obs_lost(450))
print(f"  角色记忆位置={policy._est_player}  怪物x=450  动作={kinds(actions)}")
direction = first_dir(actions)
assert direction == Direction.RIGHT, (
    f"怪物在角色右侧，应往右，实际 {direction}（旧实现会往左）"
)
print(f"  → 往 {direction.value}，方向正确")

print()
print("=" * 74)
print("二、镜像：角色在右侧、怪物在左侧，漏检时应往左")
print("=" * 74)
policy = new_policy()
policy._combat_actions(obs_seen(800, 600))
actions = policy._combat_actions(obs_lost(600))
direction = first_dir(actions)
print(f"  角色记忆位置={policy._est_player}  怪物x=600  动作={kinds(actions)}")
assert direction == Direction.LEFT, f"怪物在角色左侧应往左，实际 {direction}"
print(f"  → 往 {direction.value}，方向正确")

print()
print("=" * 74)
print("三、从未见过角色时不盲动（不能按屏幕中心瞎猜）")
print("=" * 74)
policy = new_policy()
actions = policy._combat_actions(obs_lost(450))
print(f"  动作={kinds(actions)}")
assert kinds(actions) == ["Stop"], f"应从没见过角色时停下等，实际 {kinds(actions)}"
print("  → 原地等待，不盲按方向")

print()
print("=" * 74)
print("四、漏检期间位置靠移动方向推算，不会越算越偏")
print("=" * 74)
policy = new_policy()
policy._combat_actions(obs_seen(500, 900))
start = policy._est_player
# 连续漏检多帧，期间一直在往右
for _ in range(5):
    policy._last_move_dir = Direction.RIGHT
    policy._combat_actions(obs_lost(900))
end = policy._est_player
print(f"  起点={start}  5 帧后={end}")
assert end[0] > start[0], f"往右走后估算位置应右移，实际 {start} -> {end}"
frames = (end[0] - start[0]) / policy._est_step
assert 1 <= frames <= 10, f"推算帧数应在合理范围，实际约 {frames:.0f} 帧"
print(f"  → 位置随移动平推（约 {frames:.0f} 帧 × {policy._est_step}px），幅度合理")

print()
print("=" * 74)
print("五、漏检时在攻击范围内仍要能放技能（不能只会走路）")
print("=" * 74)
policy = new_policy()
policy._combat_actions(obs_seen(500, 560))   # 建立记忆，间距很近
actions = policy._combat_actions(obs_lost(560))
print(f"  动作={kinds(actions)}")
assert any(isinstance(a, Attack) for a in actions) or any(
    isinstance(a, Turn) for a in actions
), f"近距离漏检时应能攻击或转身，实际 {kinds(actions)}"
print("  → 近身漏检仍能出手")

print()
print("=" * 74)
print("六、范围判断用真实距离，不是写死的 40px")
print("=" * 74)
# 旧实现在 abs(dx)<=40 就攻击，与 attack_range(150) 不一致：
# 距离 100 时会误判"够不着"而继续走，或反过来过早攻击。
policy = new_policy()
policy._combat_actions(obs_seen(500, 560))
actions = policy._combat_actions(obs_lost(640))   # dx≈140，在 150 内
print(f"  dx≈140（attack_range=150）动作={kinds(actions)}")
assert any(isinstance(a, Attack) for a in actions) or any(
    isinstance(a, Turn) for a in actions
), "140px 在攻击范围内，应出手而不是继续跑"
print("  → 按配置的攻击范围判定")

print()
print("=" * 74)
print("七、reset 后不残留估算位置")
print("=" * 74)
policy = new_policy()
policy._combat_actions(obs_seen(500, 600))
policy.reset()
assert policy._est_player is None
assert policy._last_move_dir is None
print("  → reset 清空推算状态")

print()
print("全部通过")
