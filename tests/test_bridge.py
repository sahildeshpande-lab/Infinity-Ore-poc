import numpy as np
from infinity.patterns.model import OscillationParams, Pattern, SafetyEnvelope
from infinity.patterns.package import assemble
from infinity.signal.bridge import SignalBridge


def test_sine_spectrum():
    env = SafetyEnvelope()
    pkg = assemble(
        Pattern("p", OscillationParams(freq_hz=100.0, amp=0.5, duration_ms=100.0)),
        env,
    )
    bridge = SignalBridge(env)
    drive, ok = bridge.package_to_drive(pkg, sr=48000)
    assert ok
    n = drive.samples.size
    spectrum = np.abs(np.fft.rfft(drive.samples))
    freqs = np.fft.rfftfreq(n, 1.0 / 48000)
    peak_freq = freqs[int(np.argmax(spectrum))]
    assert abs(peak_freq - 100.0) <= 5.0


def test_sweep_generates():
    env = SafetyEnvelope()
    pkg = assemble(
        Pattern(
            "p",
            OscillationParams(
                freq_hz=50.0,
                freq_end_hz=200.0,
                waveform="sweep",
                amp=0.4,
                duration_ms=100.0,
            ),
        ),
        env,
    )
    bridge = SignalBridge(env)
    drive, ok = bridge.package_to_drive(pkg)
    assert ok
    assert drive.samples.size > 0


def test_safety_clamp_amplitude():
    env = SafetyEnvelope(max_amp=0.5)
    pkg = assemble(
        Pattern("p", OscillationParams(freq_hz=100.0, amp=0.9, duration_ms=100.0)),
        env,
    )
    bridge = SignalBridge(env)
    drive, ok = bridge.package_to_drive(pkg)
    assert not ok
    assert np.max(np.abs(drive.samples)) <= 0.5 + 1e-9
    assert bridge.last_violations
