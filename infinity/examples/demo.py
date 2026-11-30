"""End-to-end simulated demo."""
from __future__ import annotations

from ..orb.decode import classify_pattern, decode_orb_state
from ..orb.sensor import SimEMSensor
from ..patterns.model import OscillationParams, Pattern, SafetyEnvelope
from ..patterns.package import assemble
from ..signal.bridge import SignalBridge
from ..signal.output import SimEMDriver, SimEMField
from ..telemetry.logger import RunLogger


def get_freq(prompt: str, default: int) -> int:
    raw = input(f"{prompt} [{default}]: ").strip()
    if not raw:
        return default
    try:
        val = int(raw)
        if val <= 0 or val > 20000:
            print(f" Note: Value must be in range (1 to 20000 Hz). Using default {default} Hz.")
            return default
        return val
    except ValueError:
        print(f" Note: Invalid input. Value must be in range (1 to 20000 Hz). Using default {default} Hz.")
        return default


def main() -> None:

    freq1 = get_freq("Enter first freq", 200)
    freq2 = get_freq("Enter second freq", 300)
    freq3 = get_freq("Enter thrid freq", 400)
    sr = 42000
    env = SafetyEnvelope()

    # Build three candidate patterns.
    osc1 = OscillationParams(freq_hz=freq1, amp=0.8, duration_ms=100.0)
    osc2 = OscillationParams(freq_hz=freq2, amp=0.8, duration_ms=100.0)
    osc3 = OscillationParams(freq_hz=freq3, amp=0.8, duration_ms=100.0)

    pkg1 = assemble(Pattern("p1", osc1), env, label="valid")
    pkg2 = assemble(Pattern("p2", osc2), env, label="valid")
    pkg3 = assemble(Pattern("p3", osc3), env, label="valid")
    candidates = [pkg1, pkg2, pkg3]

    # Simulated output path.
    field = SimEMField(sr=sr)
    driver = SimEMDriver(field)
    sensor = SimEMSensor(field, noise_level=0.01, seed=0)
    bridge = SignalBridge(env)

    # Prompt user which pattern to transmit/play
    choice = input("Which pattern to play (p1, p2, p3)? [p1]: ").strip().lower() or "p1"
    pkg_map = {"p1": pkg1, "p2": pkg2, "p3": pkg3}
    active_pkg = pkg_map.get(choice, pkg1)
    target_pattern_id = active_pkg.pattern.pattern_id

    # Drive the selected pattern.
    drive, ok = bridge.package_to_drive(active_pkg, sr=sr)
    print(f"Drive: {drive.samples.size} samples, sr={sr}, ok={ok}")
    if bridge.last_violations:
        print(f" violations: {bridge.last_violations}")

    driver.write(drive)
    recording = sensor.capture(drive.duration_ms, sr=sr)

    state = decode_orb_state(recording, sr=sr)
    duration_s = drive.duration_ms / 1000.0
    cycles_k = {round(k, 1): int(round(k * duration_s)) for k in state.dominant_freqs.keys()}
    print(
        f"OrbState: strength={state.field_strength:.3f}, "
        f"dominant_freqs={ {round(k, 1): round(v, 2) for k, v in state.dominant_freqs.items()} }, "
        f"cycles_k={cycles_k}, "
        f"phase_coherence={state.phase_coherence:.3f}, "
        f"stability={state.stability:.3f}"
    )

    classified = classify_pattern(state, candidates)
    print(f"Classified: {classified}")

    logger = RunLogger("runs")
    path = logger.log_run(
        run_id="demo-001",
        setup={"sr": sr, "path": "simulated", "envelope": "default"},
        input_pattern=target_pattern_id,
        expected=target_pattern_id,
        observed=classified,
        labels=["valid"],
        notes=f"simulated end-to-end demo playing {target_pattern_id}",
    )
    print(f"Run logged: {path}")


if __name__ == "__main__":
    main()
