"""白图策略（房间推进）：深渊战斗逻辑 + 房间推进 + 路径规划。"""

from __future__ import annotations

from ....core.actions import Action
from ....core.observation import Observation
from ....core.session import StepContext
from ..config import DnfConfig
from ..nav.path_planner import create_path_planner
from .abyss import AbyssPolicy
from .room_progress import RoomProgress


class WhiteMapPolicy(AbyssPolicy):
    """白图/地下城：一间一间清，清完按规划器决定往哪走。"""

    def __init__(self, config: DnfConfig, combat, session, log):
        rooms = config.dungeon.rooms
        planner = create_path_planner(
            rooms.planner,
            region=config.white_map.minimap.region,
        )
        self.room = RoomProgress(
            room_clear_frames=rooms.clear_frames,
            planner=planner,
            room_change_motion=rooms.change_motion,
        )
        self._room_serial = session.run_serial
        log.info("白图导航：rooms（规划器=%s）", planner.describe())
        super().__init__(
            config,
            combat,
            session,
            log,
            direction_provider=self._planned_direction,
        )

    def _planned_direction(self, obs: Observation, image=None) -> str:
        return self.room.advance_direction(obs, image)

    def on_run_start(self) -> None:
        self.room.reset()
        self._room_serial = self.session.run_serial
        super().on_run_start()

    def tick(self, ctx: StepContext) -> list[Action]:
        if self.session.run_serial != self._room_serial:
            self._room_serial = self.session.run_serial
            self.room.start_new_run()
        self.room.observe(ctx.obs, ctx.frame.image)
        return super().tick(ctx)
