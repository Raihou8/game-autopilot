from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

from .actions import Action, action_to_dict
from .observation import EntityRole, nearest
from .session import StepContext


class Telemetry:
    """逐帧 JSONL 记录器。默认关闭，不影响程序行为。"""

    def __init__(self, path: str | Path, enabled: bool = False):
        self.enabled = enabled
        self._file = None
        if enabled:
            target = Path(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            self._file = target.open("w", encoding="utf-8")

    def frame(
        self,
        ctx: StepContext,
        actions: Sequence[Action] = (),
        workflow: str | None = None,
    ) -> None:
        if not self.enabled or self._file is None:
            return
        obs = ctx.obs
        player = list(obs.player.center) if obs.player else None
        target = nearest(obs.of(EntityRole.ENEMY), obs.player_point())
        record = {
            "frame": ctx.frame.index,
            "t": round(ctx.frame.captured_at, 3),
            "state": ctx.state,
            "workflow": workflow,
            "player": player,
            "target": target.to_dict() if target else None,
            "entities": {role.value: len(items) for role, items in obs.entities.items()},
            "ui": sorted(obs.ui),
            "actions": [action_to_dict(action) for action in actions],
        }
        self._write(record)

    def blocked(self, ctx: StepContext, reason: str = "input_blocked") -> None:
        if not self.enabled or self._file is None:
            return
        self._write(
            {
                "frame": ctx.frame.index,
                "t": round(ctx.frame.captured_at, 3),
                "state": ctx.state,
                "event": reason,
            }
        )

    def _write(self, record: dict) -> None:
        self._file.write(json.dumps(record, ensure_ascii=False) + "\n")

    def close(self) -> None:
        if self._file is not None:
            self._file.flush()
            self._file.close()
            self._file = None
