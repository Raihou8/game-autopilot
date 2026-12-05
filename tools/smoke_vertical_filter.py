"""验证纵向过滤修复：用真实截图的包围盒做对比。

修复前：|enemy.center_y - player.center_y| <= 80   -> 大 Boss 被剔除
修复后：包围盒纵向间隙 <= 80                        -> 大 Boss 保留
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(r"H:\AI\game-autopilot")
sys.path.insert(0, str(ROOT / "src"))

from game_autopilot.games.dnf.perception import DnfPerception  # noqa: E402

# 实测数据（data/diag/boss_probe.png，2026-12-05）
BOSS = dict(center=(439, 287), size=(360, 317))
PLAYER = dict(center=(1039, 375), size=(56, 133))


def bbox(center, size):
    cx, cy = center
    w, h = size
    return (cx - w // 2, cy - h // 2, cx + w // 2, cy + h // 2)


boss_bbox = bbox(BOSS["center"], BOSS["size"])
player_bbox = bbox(PLAYER["center"], PLAYER["size"])

print(f"Boss   center={BOSS['center']} size={BOSS['size']} bbox={boss_bbox}")
print(f"角色   center={PLAYER['center']} size={PLAYER['size']} bbox={player_bbox}")
print()

dy = abs(BOSS["center"][1] - PLAYER["center"][1])
_, p_top, _, p_bottom = player_bbox
_, e_top, _, e_bottom = boss_bbox
gap = max(0, max(p_top, e_top) - min(p_bottom, e_bottom))

print(f"旧判定 |dy| = {dy}  vs 阈值 80  -> {'保留' if dy <= 80 else '剔除'}")
print(f"新判定 包围盒间隙 = {gap}  vs 阈值 80 -> {'保留' if gap <= 80 else '剔除'}")
print()

from game_autopilot.core.observation import Entity, EntityRole  # noqa: E402


def make(center, size, label, role):
    return Entity(
        label=label, role=role, confidence=0.8,
        bbox=bbox(center, size), center=center, size=size,
    )


perception = DnfPerception(detector=None, config=__import__(
    "game_autopilot.games.dnf.config", fromlist=["DnfConfig"]
).DnfConfig.model_validate({}), fps=30)

player = make(PLAYER["center"], PLAYER["size"], "player", EntityRole.PLAYER)
boss = make(BOSS["center"], BOSS["size"], "boss", EntityRole.ENEMY)

assert dy > 80, "本用例的 Boss 中心差应该超过阈值（复现原 bug）"
assert perception._vertical_overlap(player, boss), "修复后应保留这只 Boss"
print(">>> 修复后保留大体积 Boss")

print()
print("=== 回归：不同层的小怪仍要被剔除 ===")
# 角色在 y=375，另一层的小怪在 y=150，两者包围盒完全不重叠
far = make((600, 150), (60, 60), "monster", EntityRole.ENEMY)
_, f_top, _, f_bottom = far.bbox
far_gap = max(0, max(p_top, f_top) - min(p_bottom, f_bottom))
print(f"  远处小怪 y=150 包围盒间隙={far_gap}")
assert not perception._vertical_overlap(player, far), "不同层的小怪仍应剔除"
print("  → 不同层小怪仍然剔除，过滤逻辑未被削弱")

print()
print("=== 回归：同一层的小怪要保留 ===")
near = make((700, 360), (60, 60), "monster", EntityRole.ENEMY)
assert perception._vertical_overlap(player, near), "同层小怪应保留"
print("  → 同层小怪保留")

print()
print("=== 逐帧抖动：角色 y 变化不再导致 Boss 闪断 ===")
for py in range(355, 385, 3):
    p2 = make((1039, py), (56, 133), "player", EntityRole.PLAYER)
    ok = perception._vertical_overlap(p2, boss)
    old = abs(BOSS["center"][1] - py) <= 80
    print(f"  角色y={py}: 旧={'保留' if old else '剔除'}"
          f"  新={'保留' if ok else '剔除'}")
    assert ok, f"角色 y={py} 时不该丢 Boss"

print()
print("全部通过")
