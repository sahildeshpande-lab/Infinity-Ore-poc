"""Deterministic tick loop, event log, guard/reset/quarantine."""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from typing import Any

from .state import ALLOWED_TRANSITIONS, InvalidTransitionError, State


@dataclass
class Event:
    tick: int
    kind: str
    data: dict[str, Any] = field(default_factory=dict)


class Engine:
    def __init__(self, seed: int = 0, dt_ms: float = 10.0):
        self.seed = seed
        self.rng = random.Random(seed)
        self.dt_ms = dt_ms
        self.tick_count = 0
        self.state = State.IDLE
        self.events: list[Event] = []
        self._quarantine_reason: str | None = None

    def step(self, dt_ms: float | None = None) -> None:
        if self.state == State.HALTED:
            return
        self.tick_count += 1
        self.emit("tick", {"dt_ms": dt_ms if dt_ms is not None else self.dt_ms})

    def transition(self, new_state: State) -> None:
        if new_state not in ALLOWED_TRANSITIONS[self.state]:
            raise InvalidTransitionError(
                f"{self.state.name} -> {new_state.name} not allowed"
            )
        old = self.state
        self.state = new_state
        self.emit("transition", {"from": old.name, "to": new_state.name})

    def validate_state(self) -> bool:
        return self.state != State.HALTED

    def guard(self, condition: bool, reason: str) -> bool:
        if not condition:
            self.quarantine(reason)
            return False
        return True

    def quarantine(self, reason: str) -> None:
        self._quarantine_reason = reason
        if self.state == State.RUNNING:
            self.transition(State.QUARANTINED)
        else:
            self.state = State.QUARANTINED
            self.emit("quarantine", {"reason": reason})

    def reset(self) -> None:
        self.state = State.IDLE
        self._quarantine_reason = None
        self.emit("reset", {})

    def emit(self, kind: str, data: dict[str, Any]) -> None:
        self.events.append(Event(tick=self.tick_count, kind=kind, data=data))

    def event_log(self) -> list[dict[str, Any]]:
        return [{"tick": e.tick, "kind": e.kind, "data": e.data} for e in self.events]

    def dump_log(self, path: str) -> None:
        with open(path, "w") as f:
            for row in self.event_log():
                f.write(json.dumps(row) + "\n")
