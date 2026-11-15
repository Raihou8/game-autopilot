from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence

from pydantic import BaseModel

from .actions import Action
from .config import CoreConfig
from .observation import Observation
from .session import Services, StepContext, WorkflowPolicy, WorkflowStatus
from .types import Frame


class Perception(Protocol):
    def observe(self, frame: Frame) -> Observation: ...
    def reset(self) -> None: ...


class Policy(Protocol):
    def tick(self, ctx: StepContext) -> Sequence[Action]: ...
    def on_enter_state(self, state: str, ctx: StepContext) -> None: ...
    def on_exit_state(self, state: str, ctx: StepContext) -> None: ...
    def on_run_start(self) -> None: ...
    def on_run_end(self, reason: str) -> None: ...


class Workflow(Protocol):
    id: str
    policy: WorkflowPolicy

    def is_active(self, ctx: StepContext) -> bool: ...
    def step(self, ctx: StepContext) -> WorkflowStatus: ...
    def reset(self) -> None: ...


class GameIO(Protocol):
    def execute(self, actions: Sequence[Action]) -> None: ...
    def press(self, key: str) -> bool: ...
    def hold(self, direction: Any) -> None: ...
    def approach(self, direction: Any, pixels: float) -> None: ...
    def stop(self) -> None: ...
    def move_mouse(self, point: tuple[int, int]) -> None: ...
    def click(self, point: tuple[int, int], double: bool = False) -> None: ...
    def release_all(self) -> None: ...
    def is_foreground(self) -> bool: ...


@dataclass
class GameDeps:
    core: CoreConfig
    config: Any
    services: Services
    controller: Any
    movement: Any
    log: Any


@dataclass
class GameComponents:
    perception: Perception
    state_machine: Any
    policy: Policy
    workflows: Sequence[Workflow] = field(default_factory=tuple)
    keymap: Any = None
    combat: Any = None
    session: Any = None
    on_ready: Any = None


class GamePlugin(Protocol):
    id: str
    config_model: type[BaseModel]

    def create(self, deps: GameDeps) -> GameComponents: ...


__all__ = [
    "GameComponents",
    "GameDeps",
    "GameIO",
    "GamePlugin",
    "Perception",
    "Policy",
    "Workflow",
    "WorkflowPolicy",
    "WorkflowStatus",
]
