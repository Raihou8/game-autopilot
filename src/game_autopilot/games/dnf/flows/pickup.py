from __future__ import annotations

from ....core.session import StepContext


class PlayerStillness:
    """逐帧记录角色位置，判断角色是否已经停下。

    右 Ctrl 拾取要求角色处于静止状态，否则掉落聚集/拾取会被移动打断。
    检测框每帧有抖动，所以用「与锚点偏移不超过半径」而不是精确相等。
    """

    def __init__(self, frames: int, radius: float):
        self._frames = max(int(frames), 1)
        self._radius = max(float(radius), 0.0)
        self.reset()

    def reset(self) -> None:
        self._anchor: tuple[int, int] | None = None
        self._still_frames = 0
        self._last_center: tuple[int, int] | None = None

    @property
    def still_frames(self) -> int:
        return self._still_frames

    @property
    def last_center(self) -> tuple[int, int] | None:
        return self._last_center

    def update(self, ctx: StepContext) -> bool:
        player = ctx.obs.player
        center = player.center if player is not None else None
        self._last_center = center
        if center is None:
            self._anchor = None
            self._still_frames = 0
            return False
        anchor = self._anchor
        if (
            anchor is not None
            and abs(center[0] - anchor[0]) <= self._radius
            and abs(center[1] - anchor[1]) <= self._radius
        ):
            self._still_frames += 1
        else:
            self._anchor = center
            self._still_frames = 1
        return self._still_frames >= self._frames
