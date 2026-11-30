"""State machine for the Infinity engine."""
from __future__ import annotations

from enum import Enum, auto


class State(Enum):
    IDLE = auto()
    RUNNING = auto()
    QUARANTINED = auto()
    HALTED = auto()


ALLOWED_TRANSITIONS: dict[State, set[State]] = {
    State.IDLE: {State.RUNNING, State.HALTED},
    State.RUNNING: {State.IDLE, State.QUARANTINED, State.HALTED},
    State.QUARANTINED: {State.IDLE, State.HALTED},
    State.HALTED: set(),
}


class InvalidTransitionError(RuntimeError):
    pass
