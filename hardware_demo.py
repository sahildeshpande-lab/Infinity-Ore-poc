"""Infinity Physical AI — Real Hardware Audio Adapter Integration Demo.

Follows Section 8.1 (Option A - Audio Interface) and the 11-step architecture:
Pattern (1-2) -> Generator & Bridge (3-5) -> Hardware SoundCard Driver (6-7)
              -> Physical SoundCard Sensor (8) -> OrbState Decode & Classify (9-10)
              -> Parquet / Telemetry Logging (11).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
import numpy as np
import sounddevice as sd

# Infinity Core imports
from infinity.orb.decode import classify_pattern, decode_orb_state
from infinity.patterns.model import OscillationParams, Pattern, SafetyEnvelope
from infinity.patterns.package import assemble
from infinity.signal.bridge import DriveSignal, SignalBridge
from infinity.telemetry.logger import RunLogger


class SoundCardEMDriver:
    """DAC (audio out) -> power/transducer output.
    
    Implements Section 8.1 EMDriver protocol using sounddevice.
    """

    def __init__(self, sr: int = 48000, gain_a_per_unit: float = 1.0, device: int | str | None = None):
        self.sr = sr
        self.gain = gain_a_per_unit
        self.device = device
        self.peak_current_a = 0.0

    def write(self, signal: DriveSignal) -> None:
        if signal.sample_rate != self.sr:
            raise ValueError(f"Sample rate mismatch: signal {signal.sample_rate} vs driver {self.sr}")
        current = signal.samples * self.gain
        self.peak_current_a = max(self.peak_current_a, float(np.max(np.abs(current))))
        
        # Play out to DAC / speaker / coil output
        sd.play(signal.samples.astype("float32"), samplerate=self.sr, device=self.device)
        sd.wait()

    def close(self) -> None:
        sd.stop()


class SoundCardEMSensor:
    """Pick-up coil / Microphone -> amplifier -> ADC (audio in).
    
    Implements Section 8.1 EMSensor protocol using sounddevice.
    """

    def __init__(self, sr: int = 48000, gain_per_unit: float = 1.0, device: int | str | None = None):
        self.sr = sr
        self.gain = gain_per_unit
        self.device = device

    def capture(self, duration_ms: float) -> np.ndarray:
        n = int(self.sr * duration_ms / 1000.0)
        data = sd.rec(n, samplerate=self.sr, channels=1, dtype="float32", device=self.device)
        sd.wait()
        return data[:, 0].astype(np.float64) * self.gain


def list_audio_devices() -> tuple[list[tuple[int, str]], list[tuple[int, str]]]:
    """Query available input and output audio devices."""
    devices = sd.query_devices()
    inputs = []
    outputs = []
    for idx, d in enumerate(devices):
        if d["max_input_channels"] > 0:
            inputs.append((idx, d["name"]))
        if d["max_output_channels"] > 0:
            outputs.append((idx, d["name"]))
    return inputs, outputs


def save_samples_parquet(run_id: str, time_ms: np.ndarray, drive: np.ndarray, recording: np.ndarray) -> str:
    """Save raw digital samples into a compressed Apache Parquet file."""
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq

        path = Path("runs") / f"{run_id}_samples.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        table = pa.Table.from_arrays(
            [
                pa.array(time_ms, type=pa.float32()),
                pa.array(drive, type=pa.float32()),
                pa.array(recording, type=pa.float32()),
            ],
            names=["time_ms", "drive_voltage", "sensor_voltage"],
        )
        pq.write_table(table, str(path), compression="snappy")
        return str(path)
    except Exception as e:
        return f"parquet_export_skipped: {e}"


def run_hardware_cycle(
    target_pattern_id: str = "p1",
    freq1: float = 200.0,
    freq2: float = 300.0,
    freq3: float = 400.0,
    amp: float = 0.5,
    duration_ms: float = 200.0,
    sr: int = 48000,
    input_device: int | None = None,
    output_device: int | None = None,
    show_plot: bool = False,
) -> dict:
    """Execute the full 11-step physical hardware loop."""
    print("=" * 65)
    print("⚡ INFINITY PHYSICAL AI — REAL HARDWARE INTEGRATION")
    print("=" * 65)

    # 1. User Input & 2. Pattern Library
    env = SafetyEnvelope(max_amp=0.8, max_duration_ms=5000.0)
    osc1 = OscillationParams(freq_hz=freq1, amp=amp, duration_ms=duration_ms, waveform="sine")
    osc2 = OscillationParams(freq_hz=freq2, amp=amp, duration_ms=duration_ms, waveform="sine")
    osc3 = OscillationParams(freq_hz=freq3, amp=amp, duration_ms=duration_ms, waveform="sine")

    pkg1 = assemble(Pattern("p1", osc1), env, label="valid")
    pkg2 = assemble(Pattern("p2", osc2), env, label="valid")
    pkg3 = assemble(Pattern("p3", osc3), env, label="valid")
    candidates = [pkg1, pkg2, pkg3]
    pkg_map = {"p1": pkg1, "p2": pkg2, "p3": pkg3}
    active_pkg = pkg_map.get(target_pattern_id, pkg1)

    print(f"\n[Step 1-2] Selected Pattern: {active_pkg.pattern.pattern_id}")
    print(f"           Commanded Freq : {active_pkg.pattern.oscillation.freq_hz:.1f} Hz | Amp: {active_pkg.pattern.oscillation.amp:.2f} | Dur: {duration_ms} ms")

    # 3. Mathematical Generation & 4. Digital Samples & 5. Safety Check
    bridge = SignalBridge(env)
    drive_signal, clamped = bridge.package_to_drive(active_pkg, sr=sr)
    print(f"[Step 3-5] Drive Signal Ready: {len(drive_signal.samples)} samples @ {sr} Hz (Clamped: {clamped})")

    # 6. Hardware Drive & 7. Physical Field
    driver = SoundCardEMDriver(sr=sr, gain_a_per_unit=1.0, device=output_device)
    sensor = SoundCardEMSensor(sr=sr, gain_per_unit=1.0, device=input_device)

    print(f"[Step 6-7] Transmitting physical drive through output device [{output_device}]...")
    driver.write(drive_signal)

    # 8. Measure the Field (Real sensor recording)
    print(f"[Step 8]   Measuring physical response via input device [{input_device}]...")
    recording = sensor.capture(duration_ms=duration_ms)
    print(f"           Sensor capture completed: {len(recording)} physical samples recorded.")

    # 9. Analyze & Decode
    state = decode_orb_state(recording, sr=sr)
    classified = classify_pattern(state, candidates)

    print("\n[Step 9]   Decoded OrbState Telemetry:")
    print(f"           • Field Strength (RMS) : {state.field_strength:.3f}")
    dom_str = ", ".join(f"{k:.1f}Hz: {v:.1f}" for k, v in list(state.dominant_freqs.items())[:3])
    print(f"           • Dominant Frequencies : {{{dom_str}}}")
    print(f"           • Phase Coherence      : {state.phase_coherence:.3f}")
    print(f"           • Stability            : {state.stability:.3f}")
    print(f"           • Classified Pattern   : {classified} (Expected: {active_pkg.pattern.pattern_id})")

    # 10. Feedback Check
    freq_target = active_pkg.pattern.oscillation.freq_hz
    dominant_peak = list(state.dominant_freqs.keys())[0] if state.dominant_freqs else 0.0
    freq_error = abs(dominant_peak - freq_target)
    print(f"\n[Step 10]  Feedback & Diagnostics:")
    print(f"           • Frequency Error: {freq_error:.2f} Hz")
    if freq_error > 10.0:
        print("           ⚠️ Note: Physical acoustic/sensor path had ambient noise or frequency drift.")
    else:
        print("           ✅ Resonance confirmed within strict tolerance.")

    # 11. Final Output & Persistence
    run_id = f"hw-{active_pkg.pattern.pattern_id}"
    time_ms = np.linspace(0, duration_ms, len(recording))
    parquet_path = save_samples_parquet(run_id, time_ms, drive_signal.samples, recording)

    logger = RunLogger("runs")
    logger.log_run(
        run_id=run_id,
        setup={"sr": sr, "input_device": input_device, "output_device": output_device},
        input_pattern=active_pkg.pattern.pattern_id,
        expected=active_pkg.pattern.pattern_id,
        observed=classified,
        labels=[active_pkg.label],
        notes=f"Physical soundcard hardware run. Parquet: {parquet_path}",
    )
    print(f"\n[Step 11]  Telemetry logged -> runs/hardware-runs.jsonl")
    print(f"           Digital Samples -> {parquet_path}")

    # Optional Plot
    if show_plot:
        try:
            import matplotlib.pyplot as plt

            plt.figure(figsize=(10, 4))
            plt.plot(time_ms[:min(len(time_ms), 1000)], recording[:min(len(recording), 1000)], label="Physical Sensor")
            plt.plot(time_ms[:min(len(time_ms), 1000)], drive_signal.samples[:min(len(time_ms), 1000)], "--", alpha=0.6, label="Drive Command")
            plt.title(f"Infinity Hardware Execution — Pattern {active_pkg.pattern_id} ({freq_target} Hz)")
            plt.xlabel("Time (ms)")
            plt.ylabel("Voltage / Normalized Amplitude")
            plt.grid(True, alpha=0.3)
            plt.legend()
            plt.tight_layout()
            plt.show()
        except Exception as e:
            print(f"Plotting skipped: {e}")

    return {
        "run_id": run_id,
        "pattern_id": active_pkg.pattern.pattern_id,
        "classified": classified,
        "field_strength": state.field_strength,
        "phase_coherence": state.phase_coherence,
        "stability": state.stability,
        "parquet_path": parquet_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Infinity Physical AI Hardware Audio Adapter Demo")
    parser.add_argument("--pattern", type=str, default="p1", choices=["p1", "p2", "p3"], help="Pattern to transmit")
    parser.add_argument("--freq1", type=float, default=200.0, help="p1 frequency (Hz)")
    parser.add_argument("--freq2", type=float, default=300.0, help="p2 frequency (Hz)")
    parser.add_argument("--freq3", type=float, default=400.0, help="p3 frequency (Hz)")
    parser.add_argument("--amp", type=float, default=0.5, help="Drive amplitude [0.0 - 0.8]")
    parser.add_argument("--duration", type=float, default=200.0, help="Duration in ms")
    parser.add_argument("--sr", type=int, default=48000, help="Audio sample rate (Hz)")
    parser.add_argument("--input-device", type=int, default=None, help="Audio input device index")
    parser.add_argument("--output-device", type=int, default=None, help="Audio output device index")
    parser.add_argument("--list-devices", action="store_true", help="List audio devices and exit")
    parser.add_argument("--plot", action="store_true", help="Display waveform graph")

    args = parser.parse_args()

    if args.list_devices:
        inputs, outputs = list_audio_devices()
        print("\nAvailable Audio Input Devices (Microphone / Sensor):")
        for idx, name in inputs:
            print(f"  [{idx}] {name}")
        print("\nAvailable Audio Output Devices (Headphones / Transmitter Coil):")
        for idx, name in outputs:
            print(f"  [{idx}] {name}")
        return

    run_hardware_cycle(
        target_pattern_id=args.pattern,
        freq1=args.freq1,
        freq2=args.freq2,
        freq3=args.freq3,
        amp=args.amp,
        duration_ms=args.duration,
        sr=args.sr,
        input_device=args.input_device,
        output_device=args.output_device,
        show_plot=args.plot,
    )


if __name__ == "__main__":
    main()
