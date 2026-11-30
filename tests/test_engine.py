from infinity.core.engine import Engine
from infinity.core.state import InvalidTransitionError, State
import pytest


def test_step_increments_tick():
    e = Engine()
    e.step()
    e.step()
    assert e.tick_count == 2


def test_valid_transition():
    e = Engine()
    e.transition(State.RUNNING)
    assert e.state == State.RUNNING


def test_invalid_transition_raises():
    e = Engine()
    with pytest.raises(InvalidTransitionError):
        e.transition(State.QUARANTINED)


def test_quarantine_from_running():
    e = Engine()
    e.transition(State.RUNNING)
    e.quarantine("boom")
    assert e.state == State.QUARANTINED


def test_guard_false_quarantines():
    e = Engine()
    e.transition(State.RUNNING)
    assert e.guard(False, "bad") is False
    assert e.state == State.QUARANTINED


def test_10000_steps_no_drift():
    e = Engine(dt_ms=10.0)
    for _ in range(10000):
        e.step()
    assert e.tick_count == 10000
    assert e.validate_state()
