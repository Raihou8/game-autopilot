from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Generic, Sequence, TypeVar

from .observation import Observation
from .session import StepContext

StateT = TypeVar("StateT", bound=Enum)
Condition = Callable[[Observation], bool]
Hook = Callable[[StepContext], None]


@dataclass(frozen=True)
class _Transition(Generic[StateT]):
    target: StateT
    when: Condition
    priority: int


class StateMachine(Generic[StateT]):
    """状态转移是当前观测的纯函数。"""

    def __init__(self, initial: StateT):
        self._state = initial
        self._previous: StateT | None = None
        self._transitions: dict[StateT, list[_Transition[StateT]]] = {}
        self._enter: dict[StateT, list[Hook]] = {}
        self._exit: dict[StateT, list[Hook]] = {}
        self._history: deque[tuple[float, StateT, StateT]] = deque(maxlen=100)

    @property
    def state(self) -> StateT:
        return self._state

    @property
    def previous(self) -> StateT | None:
        return self._previous

    def add(
        self,
        source: StateT,
        target: StateT,
        when: Condition,
        priority: int = 0,
    ) -> "StateMachine[StateT]":
        self._transitions.setdefault(source, []).append(
            _Transition(target=target, when=when, priority=priority)
        )
        self._transitions[source].sort(key=lambda item: -item.priority)
        return self

    def on_enter(self, state: StateT, hook: Hook) -> "StateMachine[StateT]":
        self._enter.setdefault(state, []).append(hook)
        return self

    def on_exit(self, state: StateT, hook: Hook) -> "StateMachine[StateT]":
        self._exit.setdefault(state, []).append(hook)
        return self

    def update(self, obs: Observation, ctx: StepContext | None = None) -> StateT:
        for transition in self._transitions.get(self._state, ()):
            if not transition.when(obs):
                continue
            self._fire_exit(ctx)
            self._previous = self._state
            self._state = transition.target
            self._history.append((obs.frame_index, self._previous, self._state))
            self._fire_enter(ctx)
            return self._state
        return self._state

    def force(self, state: StateT, ctx: StepContext | None = None) -> None:
        if state == self._state:
            return
        self._fire_exit(ctx)
        self._previous = self._state
        self._state = state
        self._fire_enter(ctx)

    def fire_enter_current(self, ctx: StepContext | None = None) -> None:
        self._fire_enter(ctx)

    def history(self, count: int = 10) -> Sequence[tuple[float, StateT, StateT]]:
        return tuple(self._history)[-count:]

    def _fire_enter(self, ctx: StepContext | None) -> None:
        if ctx is None:
            return
        for hook in self._enter.get(self._state, ()):
            hook(ctx)

    def _fire_exit(self, ctx: StepContext | None) -> None:
        if ctx is None:
            return
        for hook in self._exit.get(self._state, ()):
            hook(ctx)
