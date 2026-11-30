from infinity.patterns.model import OscillationParams, Pattern, SafetyEnvelope
from infinity.patterns.labeling import label_package
from infinity.patterns.package import assemble
from infinity.signal.bridge import SignalBridge


def test_over_amp_labeled_bad():
    env = SafetyEnvelope(max_amp=0.5)
    pkg = assemble(
        Pattern("p", OscillationParams(freq_hz=100.0, amp=0.9)),
        env,
    )
    labeled = label_package(pkg)
    assert labeled.label == "bad_scenario"


def test_over_amp_clamped_at_bridge():
    env = SafetyEnvelope(max_amp=0.5)
    pkg = assemble(
        Pattern("p", OscillationParams(freq_hz=100.0, amp=0.9)),
        env,
    )
    bridge = SignalBridge(env)
    _, ok = bridge.package_to_drive(pkg)
    assert not ok
    assert bridge.last_violations


def test_extreme_duration_truncated():
    env = SafetyEnvelope(max_duration_ms=50.0)
    pkg = assemble(
        Pattern("p", OscillationParams(freq_hz=100.0, duration_ms=200.0)),
        env,
    )
    bridge = SignalBridge(env)
    drive, ok = bridge.package_to_drive(pkg)
    assert not ok
    assert drive.duration_ms <= 50.0 + 1e-6
