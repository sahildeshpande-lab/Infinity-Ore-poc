"""INFINITY — Interactive Streamlit Dashboard & Virtual Hardware Simulator."""
from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import sounddevice as sd
import streamlit as st

from infinity.core.engine import Engine
from infinity.core.state import ALLOWED_TRANSITIONS, InvalidTransitionError, State
from infinity.orb.decode import classify_pattern, decode_orb_state
from infinity.orb.sensor import SimEMSensor
from infinity.patterns.model import Label, OscillationParams, Pattern, SafetyEnvelope, Waveform
from infinity.patterns.package import assemble
from infinity.signal.bridge import SignalBridge
from infinity.signal.output import SimEMDriver, SimEMField
from infinity.telemetry.logger import RunLogger
from hardware_demo import SoundCardEMDriver, SoundCardEMSensor

# Page configuration
st.set_page_config(
    page_title="Infinity Physical AI Simulator",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for red-highlighted alert boxes and input error borders
st.markdown(
    """
    <style>
    .error-box {
        background-color: #ffebee;
        border: 2px solid #d32f2f;
        border-radius: 8px;
        padding: 16px;
        margin-bottom: 20px;
    }
    .error-title {
        color: #c62828;
        font-weight: bold;
        font-size: 16px;
        margin-bottom: 6px;
    }
    .error-note {
        color: #b71c1c;
        font-size: 14px;
        margin: 0;
    }
    .state-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 6px;
        font-weight: bold;
        font-size: 13px;
        letter-spacing: 0.5px;
    }
    .state-IDLE { background-color: #e0e0e0; color: #333333; }
    .state-RUNNING { background-color: #e8f5e9; color: #2e7d32; border: 1px solid #81c784; }
    .state-QUARANTINED { background-color: #ffebee; color: #c62828; border: 1px solid #e57373; }
    .state-HALTED { background-color: #212121; color: #ffffff; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("⚡ INFINITY — Virtual Hardware & Signal Analyzer")
st.markdown(
    "Interactive dashboard for synthesizing oscillation patterns, running through "
    "audited virtual hardware safety envelopes, decoding sensor telemetry, and pattern matching."
)

# ---------------------------------------------------------
# Sidebar: Pattern Configurations
# ---------------------------------------------------------
st.sidebar.header("🎛️ 1. Pattern Configurations")

def pattern_ui(pid: str, def_f: float, def_w: str = "sine"):
    with st.sidebar.expander(f"📦 Pattern {pid} Settings", expanded=(pid == "p1")):
        col_a, col_b = st.columns(2)
        with col_a:
            freq = st.number_input(f"{pid} Freq (Hz)", min_value=1.0, max_value=20000.0, value=def_f, step=10.0, key=f"f_{pid}")
            waveform = st.selectbox(f"{pid} Waveform", options=["sine", "pulse", "sweep", "am", "fm"], index=["sine", "pulse", "sweep", "am", "fm"].index(def_w), key=f"w_{pid}")
        with col_b:
            amp = st.number_input(f"{pid} Amp", min_value=0.01, max_value=1.0, value=0.5, step=0.05, key=f"a_{pid}")
            phase = st.number_input(f"{pid} Phase (rad)", min_value=-6.28, max_value=6.28, value=0.0, step=0.1, key=f"ph_{pid}")
        
        label = st.selectbox(f"{pid} Expected Label", options=["valid", "deviating", "bad_scenario", "edge_case"], index=0, key=f"lbl_{pid}")

        # Dynamic contextual inputs based on waveform choice
        duty = 1.0
        freq_end = None
        mod_freq = None
        mod_depth = 0.0

        if waveform == "pulse":
            duty = st.slider(f"{pid} Duty Cycle", min_value=0.05, max_value=1.0, value=0.5, step=0.05, key=f"duty_{pid}")
        elif waveform == "sweep":
            freq_end = st.number_input(f"{pid} End Freq (Hz)", min_value=1.0, max_value=20000.0, value=def_f * 2, step=10.0, key=f"fend_{pid}")
        elif waveform in ("am", "fm"):
            col_m1, col_m2 = st.columns(2)
            with col_m1:
                mod_freq = st.number_input(f"{pid} Mod Freq (Hz)", min_value=1.0, max_value=2000.0, value=20.0, step=5.0, key=f"mf_{pid}")
            with col_m2:
                mod_depth = st.slider(f"{pid} Mod Depth", min_value=0.0, max_value=1.0, value=0.5, step=0.05, key=f"md_{pid}")

        return {
            "freq_hz": float(freq),
            "amp": float(amp),
            "phase_rad": float(phase),
            "waveform": waveform,
            "duty": float(duty),
            "freq_end_hz": float(freq_end) if freq_end is not None else None,
            "mod_freq_hz": float(mod_freq) if mod_freq is not None else None,
            "mod_depth": float(mod_depth),
            "label": label,
        }

p1_data = pattern_ui("p1", 100.0, "sine")
p2_data = pattern_ui("p2", 200.0, "pulse")
p3_data = pattern_ui("p3", 300.0, "sweep")

duration_ms = st.sidebar.slider("Signal Duration (ms)", min_value=20.0, max_value=1000.0, value=120.0, step=10.0)

# ---------------------------------------------------------
# Sidebar: Hardware & State Machine
# ---------------------------------------------------------
st.sidebar.header("⚙️ 2. Hardware & FSM Controls")

requested_fsm_state = st.sidebar.selectbox(
    "FSM Engine State",
    options=["RUNNING", "IDLE", "QUARANTINED", "HALTED"],
    index=0,
    help="Controls the Finite State Machine (infinity/core/state.py)",
)

execution_mode = st.sidebar.radio(
    "Select Driver / Sensor Mode",
    options=["Virtual Simulation (Software)", "Physical Hardware (Sound Card / DAC & ADC)"],
    index=0,
)

hw_input_device = None
hw_output_device = None

if execution_mode.startswith("Physical"):
    all_devs = sd.query_devices()
    in_devs = {f"[{i}] {d['name']}": i for i, d in enumerate(all_devs) if d["max_input_channels"] > 0}
    out_devs = {f"[{i}] {d['name']}": i for i, d in enumerate(all_devs) if d["max_output_channels"] > 0}

    selected_in = st.sidebar.selectbox("Audio Input (Sensor / Mic)", options=list(in_devs.keys()))
    selected_out = st.sidebar.selectbox("Audio Output (Transmitter / DAC)", options=list(out_devs.keys()))
    hw_input_device = in_devs[selected_in]
    hw_output_device = out_devs[selected_out]
    sr = st.sidebar.selectbox("Sample Rate (sr)", options=[44100, 48000], index=0)
    noise_level = 0.0
else:
    sr = st.sidebar.selectbox("Sample Rate (sr)", options=[22050, 42000, 44100, 48000], index=1)
    noise_level = st.sidebar.slider("Simulated Noise (σ)", min_value=0.0, max_value=0.1, value=0.01, step=0.005)

max_safety_amp = st.sidebar.number_input("Safety Max Amplitude (V/Gain)", min_value=0.1, max_value=1.0, value=0.8, step=0.05)

# Input Range Validation
validation_errors: list[str] = []
for pid, pdata in [("p1", p1_data), ("p2", p2_data), ("p3", p3_data)]:
    if pdata["freq_hz"] <= 0:
        validation_errors.append(f"{pid} Frequency must be > 0")
    if not (0.0 <= pdata["amp"] <= 1.0):
        validation_errors.append(f"{pid} Amplitude must be in range [0.0, 1.0]")
    if not (0.0 < pdata["duty"] <= 1.0):
        validation_errors.append(f"{pid} Duty must be in range (0.0, 1.0]")
    if pdata["waveform"] == "sweep" and (pdata["freq_end_hz"] is None or pdata["freq_end_hz"] <= 0):
        validation_errors.append(f"{pid} Sweep requires freq_end_hz > 0")
    if pdata["waveform"] in ("am", "fm") and (pdata["mod_freq_hz"] is None or pdata["mod_freq_hz"] <= 0):
        validation_errors.append(f"{pid} {pdata['waveform'].upper()} requires mod_freq_hz > 0")

if validation_errors:
    err_items = "".join(f"<li>{msg}</li>" for msg in validation_errors)
    st.markdown(
        f"""
        <div class="error-box">
            <div class="error-title">⚠️ Input Range Warning</div>
            <p class="error-note"><strong>Note: Value must be in range!</strong> Please adjust the highlighted parameters:</p>
            <ul style="color: #b71c1c; margin: 8px 0 0 20px;">
                {err_items}
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()

calculated_samples = int(sr * (duration_ms / 1000.0))
duration_s = duration_ms / 1000.0
st.sidebar.info(f"**Buffer Size:** `{calculated_samples}` samples ({duration_ms:.1f} ms @ {sr} Hz)")

# Transmission selection
st.sidebar.header("🚀 3. Transmission")
target_pattern_id = st.sidebar.radio(
    "Which pattern to transmit through the coil?",
    options=["p1", "p2", "p3"],
    index=0,
)

# ---------------------------------------------------------
# FSM State Machine Execution
# ---------------------------------------------------------
engine = Engine(seed=42)

# State transitions
if requested_fsm_state == "RUNNING":
    engine.transition(State.RUNNING)
elif requested_fsm_state == "QUARANTINED":
    engine.transition(State.RUNNING)
    engine.quarantine("Operator commanded QUARANTINE from UI")
elif requested_fsm_state == "HALTED":
    engine.transition(State.HALTED)
# IDLE is initial state

# Visual State Machine Banner
fsm_color = {
    State.IDLE: "gray",
    State.RUNNING: "green",
    State.QUARANTINED: "red",
    State.HALTED: "black",
}[engine.state]

st.markdown(
    f"""
    <div style="display: flex; align-items: center; gap: 15px; margin-bottom: 15px; background: #f8f9fa; padding: 10px 16px; border-radius: 8px; border-left: 6px solid {fsm_color};">
        <span style="font-weight: bold; color: #555;">FSM Engine State:</span>
        <span class="state-badge state-{engine.state.name}">{engine.state.name}</span>
        <span style="font-size: 13px; color: #666;">Allowed transitions from here: <strong>{[s.name for s in ALLOWED_TRANSITIONS[engine.state]]}</strong></span>
    </div>
    """,
    unsafe_allow_html=True,
)

if engine.state == State.HALTED:
    st.error("🛑 **Engine is HALTED.** The system has entered permanent terminal shutdown. Reload app to re-initialize.")
    st.stop()
elif engine.state == State.QUARANTINED:
    st.warning(f"⚠️ **Engine is QUARANTINED.** Output drive is isolated. Reason: `{engine._quarantine_reason}`.")
    st.stop()
elif engine.state == State.IDLE:
    st.info("ℹ️ **Engine is IDLE.** Standby mode. Select 'RUNNING' in sidebar to execute drive.")
    st.stop()

# ---------------------------------------------------------
# Build Pattern Packages & Run Chain
# ---------------------------------------------------------
env = SafetyEnvelope(max_amp=float(max_safety_amp), max_duration_ms=10000.0)

def make_osc(pdata: dict) -> OscillationParams:
    return OscillationParams(
        freq_hz=pdata["freq_hz"],
        amp=pdata["amp"],
        phase_rad=pdata["phase_rad"],
        duration_ms=duration_ms,
        waveform=pdata["waveform"],
        duty=pdata["duty"],
        freq_end_hz=pdata["freq_end_hz"],
        mod_freq_hz=pdata["mod_freq_hz"],
        mod_depth=pdata["mod_depth"],
    )

pkg1 = assemble(Pattern("p1", make_osc(p1_data)), env, label=p1_data["label"])
pkg2 = assemble(Pattern("p2", make_osc(p2_data)), env, label=p2_data["label"])
pkg3 = assemble(Pattern("p3", make_osc(p3_data)), env, label=p3_data["label"])
candidates = [pkg1, pkg2, pkg3]
pkg_map = {"p1": pkg1, "p2": pkg2, "p3": pkg3}
active_pkg = pkg_map[target_pattern_id]

bridge = SignalBridge(env)
drive, ok = bridge.package_to_drive(active_pkg, sr=sr)

# Execute Driver / Sensor
if execution_mode.startswith("Physical"):
    with st.spinner("Transmitting physical drive through sound card and capturing response..."):
        driver = SoundCardEMDriver(sr=sr, gain_a_per_unit=1.0, device=hw_output_device)
        sensor = SoundCardEMSensor(sr=sr, gain_per_unit=1.0, device=hw_input_device)
        driver.write(drive)
        recording = sensor.capture(drive.duration_ms)
else:
    field = SimEMField(sr=sr)
    driver = SimEMDriver(field)
    sensor = SimEMSensor(field, noise_level=noise_level, seed=42)
    driver.write(drive)
    recording = sensor.capture(drive.duration_ms, sr=sr)

state = decode_orb_state(recording, sr=sr)
classified = classify_pattern(state, candidates)

# Cycles k calculation
cycles_k = {round(k, 1): int(round(k * duration_s)) for k in state.dominant_freqs.keys()}
first_freq = list(state.dominant_freqs.keys())[0] if state.dominant_freqs else 0.0
first_peak = list(state.dominant_freqs.values())[0] if state.dominant_freqs else 0.0
first_k = cycles_k.get(round(first_freq, 1), 0)

# Safety check banner
mode_badge = "🔌 **Physical Hardware Mode Active**" if execution_mode.startswith("Physical") else "💻 **Virtual Simulation Mode**"
if ok and not bridge.last_violations:
    st.success(f"{mode_badge} | **Safety Envelope Passed:** Drive signal verified ({drive.samples.size} samples, sr={sr}, ok={ok})")
else:
    st.warning(f"{mode_badge} | **Safety Envelope Clamping Active:** Violations detected: {bridge.last_violations}")

# ---------------------------------------------------------
# Metrics Dashboard
# ---------------------------------------------------------
st.subheader("📊 Decoded OrbState Telemetry")

col_m1, col_m2, col_m3, col_m4, col_m5, col_m6 = st.columns(6)
with col_m1:
    st.metric(
        label="Strength (RMS)",
        value=f"{state.field_strength:.3f}",
        help="Root Mean Square effective volume: amp / sqrt(2)",
    )
with col_m2:
    st.metric(
        label="Detected Pitch",
        value=f"{first_freq:.1f} Hz",
        help="Fundamental peak frequency measured via FFT",
    )
with col_m3:
    st.metric(
        label="Cycles Count (k)",
        value=f"{first_k} cycles",
        help="Number of full cycles inside recording buffer: k = f * T",
    )
with col_m4:
    st.metric(
        label="Spectral Peak",
        value=f"{first_peak:.1f}",
        help="Unnormalized FFT Hann peak height",
    )
with col_m5:
    st.metric(
        label="Phase Coherence",
        value=f"{state.phase_coherence:.3f}",
        help="1.000 represents pure harmonic tone with zero phase slip",
    )
with col_m6:
    st.metric(
        label="Stability",
        value=f"{state.stability:.3f}",
        help="1.0 - (Envelope noise std / Mean volume)",
    )

st.markdown("---")

# ---------------------------------------------------------
# Visualizations
# ---------------------------------------------------------
col_v1, col_v2 = st.columns(2)

with col_v1:
    st.markdown(f"#### 🌊 Time-Domain Waveform (`{active_pkg.pattern.oscillation.waveform.upper()}`)")
    fig_time, ax_time = plt.subplots(figsize=(7, 3.5))
    time_ms = np.linspace(0, drive.duration_ms, drive.samples.size)
    display_limit = min(drive.samples.size, int(sr * 0.035))  # first 35 ms
    ax_time.plot(time_ms[:display_limit], recording[:display_limit], color="#1f77b4", lw=1.5, label="Sensor Recording")
    ax_time.plot(time_ms[:display_limit], drive.samples[:display_limit], color="#ff7f0e", lw=1.0, ls="--", alpha=0.7, label="Drive Target")
    ax_time.axhline(max_safety_amp, color="red", linestyle=":", alpha=0.6, label=f"Safety Max ({max_safety_amp:.1f})")
    ax_time.axhline(-max_safety_amp, color="red", linestyle=":", alpha=0.6)
    ax_time.set_xlabel("Time (ms)")
    ax_time.set_ylabel("Amplitude")
    ax_time.set_title(f"First {time_ms[display_limit-1]:.1f} ms of Oscillation")
    ax_time.grid(True, alpha=0.3)
    ax_time.legend(loc="upper right", fontsize=8)
    st.pyplot(fig_time)

with col_v2:
    st.markdown("#### 📈 FFT Spectrum & Resonance Peak ($|X[k]|$)")
    fig_freq, ax_freq = plt.subplots(figsize=(7, 3.5))
    n = len(recording)
    window = np.hanning(n)
    spectrum = np.abs(np.fft.rfft(recording * window))
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    
    max_plot_freq = min(sr / 2, max(600.0, float(max(p1_data['freq_hz'], p2_data['freq_hz'], p3_data['freq_hz'])) * 1.5))
    mask = freqs <= max_plot_freq
    ax_freq.plot(freqs[mask], spectrum[mask], color="#2ca02c", lw=1.5, label="FFT Magnitude")
    if first_freq > 0:
        ax_freq.plot([first_freq], [first_peak], "ro", label=f"Peak: {first_freq:.1f} Hz ({first_peak:.1f})")
        ax_freq.axvline(first_freq, color="red", linestyle="--", alpha=0.5)
    ax_freq.set_xlabel("Frequency (Hz)")
    ax_freq.set_ylabel("Magnitude")
    ax_freq.set_title(f"Frequency Spectrum (Dominant Bin k={first_k})")
    ax_freq.grid(True, alpha=0.3)
    ax_freq.legend(loc="upper right", fontsize=8)
    st.pyplot(fig_freq)

# ---------------------------------------------------------
# Classification & Pattern Matching Breakdown
# ---------------------------------------------------------
st.markdown("---")
col_c1, col_c2 = st.columns([1, 2])

with col_c1:
    st.markdown("#### 🎯 Pattern Match Result")
    is_match = (classified == target_pattern_id)
    if is_match:
        st.success(f"### Classified: **`{classified}`**\n\nExact match confirmed with candidate `{target_pattern_id}`!")
    else:
        st.error(f"### Classified: **`{classified}`**\n\nExpected `{target_pattern_id}` but identified `{classified}`.")

with col_c2:
    st.markdown("#### 🔍 Candidate Distance & Score Matrix")
    match_data = []
    tol_hz = 10.0
    for pkg in candidates:
        target_f = pkg.pattern.oscillation.freq_hz
        closest_detected = min(state.dominant_freqs.keys(), key=lambda f: abs(f - target_f)) if state.dominant_freqs else 0.0
        dist = abs(closest_detected - target_f)
        score = max(0.0, 1.0 - dist / tol_hz) if dist <= tol_hz else 0.0
        status = "WINNER" if pkg.pattern.pattern_id == classified else ("Tolerated" if dist <= tol_hz else "Rejected")
        match_data.append({
            "Pattern ID": pkg.pattern.pattern_id,
            "Waveform": pkg.pattern.oscillation.waveform,
            "Target Freq (Hz)": f"{target_f:.1f}",
            "Detected Freq (Hz)": f"{closest_detected:.1f}",
            "Distance Error": f"{dist:.2f} Hz",
            "Match Score": f"{score:.3f}",
            "Label": pkg.label,
            "Status": status,
        })
    st.dataframe(match_data, use_container_width=True)

# ---------------------------------------------------------
# Telemetry & Parquet Digital Samples Storage
# ---------------------------------------------------------
run_tag = f"st-{'hw' if execution_mode.startswith('Physical') else 'sim'}-{target_pattern_id}"
time_axis_ms = np.linspace(0, drive.duration_ms, len(recording))

try:
    parquet_out = Path("runs") / f"{run_tag}_samples.parquet"
    parquet_out.parent.mkdir(parents=True, exist_ok=True)
    sample_table = pa.Table.from_arrays(
        [
            pa.array(time_axis_ms, type=pa.float32()),
            pa.array(drive.samples, type=pa.float32()),
            pa.array(recording, type=pa.float32()),
        ],
        names=["time_ms", "drive_voltage", "sensor_voltage"],
    )
    pq.write_table(sample_table, str(parquet_out), compression="snappy")
    parquet_status = f" | Samples saved to `{parquet_out}`"
except Exception as e:
    parquet_status = ""

logger = RunLogger("runs")
logged_path = logger.log_run(
    run_id=run_tag,
    setup={"sr": sr, "duration_ms": duration_ms, "samples": calculated_samples, "mode": execution_mode},
    input_pattern=target_pattern_id,
    expected=target_pattern_id,
    observed=classified,
    labels=[active_pkg.label],
    notes=f"Streamlit interactive run ({execution_mode}) with FSM: {engine.state.name}",
)

st.caption(f"📁 Telemetry logged to `{logged_path}`{parquet_status} | Finite State Machine: `State.{engine.state.name}`")
