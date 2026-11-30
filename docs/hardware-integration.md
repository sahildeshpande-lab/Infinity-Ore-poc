# Real Hardware Audio Adapter Integration Guide (`docs/hardware-integration.md`)

This guide explains how to run the physical audio interface hardware integration with the Infinity Physical AI engine using [hardware_demo.py](file:///c:/Users/Solace/Documents/Inifinity-one/hardware_demo.py).

---

## 1. Overview & Architectural Alignment

In accordance with Section 8.1 of the Infinity Physical AI Engineering Report, [hardware_demo.py](file:///c:/Users/Solace/Documents/Inifinity-one/hardware_demo.py) replaces the software simulation classes with real soundcard drivers:

* **Output Driver (`SoundCardEMDriver`):** Sends the commanded drive waveform out through the computer's Digital-to-Analog Converter (DAC) — 3.5mm headphone jack, USB audio interface, or current amplifier.
* **Input Sensor (`SoundCardEMSensor`):** Captures physical return signals via the computer's Analog-to-Digital Converter (ADC) — 3.5mm microphone jack or pickup coil.
* **Continuous Storage:** Saves the captured raw digital samples into a high-compression `.parquet` file in `runs/`.

```mermaid
flowchart LR
    A["Pattern Library (p1, p2, p3)"] --> B["SignalBridge & Safety Clamp"]
    B --> C["SoundCardEMDriver (Audio Out / DAC)"]
    C --> D["Physical Output (Coil / Speaker)"]
    D -.->|"Physical Acoustic / EM Return"| E["Physical Sensor (Pickup Coil / Mic)"]
    E --> F["SoundCardEMSensor (Audio In / ADC)"]
    F --> G["OrbState Decoder (FFT, RMS, Coherence, Stability)"]
    G --> H["Pattern Classifier"]
    H --> I["runs/hw-p1_samples.parquet"]
```

---

## 2. Usage Instructions

### Step 1: List Available Audio Hardware Devices
To see all connected physical inputs (microphones, pickup coils) and outputs (headphones, induction coils):

```powershell
python hardware_demo.py --list-devices
```

### Step 2: Run End-to-End Hardware Cycle

```powershell
# Run with default system audio devices
python hardware_demo.py --pattern p1 --duration 200 --sr 48000

# Run targeting specific hardware device indexes (e.g., input 1, output 3)
python hardware_demo.py --pattern p2 --input-device 1 --output-device 3 --plot
```

---

## 3. Command Line Arguments

| Argument | Default | Description |
| :--- | :--- | :--- |
| `--pattern` | `p1` | Which candidate pattern to transmit (`p1`, `p2`, or `p3`). |
| `--freq1` | `200.0` | Frequency for pattern `p1` in Hz. |
| `--freq2` | `300.0` | Frequency for pattern `p2` in Hz. |
| `--freq3` | `400.0` | Frequency for pattern `p3` in Hz. |
| `--amp` | `0.5` | Peak drive amplitude (enforced $\le 0.8$ by safety). |
| `--duration`| `200.0` | Playback duration in milliseconds. |
| `--sr` | `48000` | Audio sampling rate in Hertz. |
| `--input-device` | `None` | Audio in / ADC device index from `--list-devices`. |
| `--output-device`| `None` | Audio out / DAC device index from `--list-devices`. |
| `--plot` | `False` | Display interactive Matplotlib waveform plot. |
| `--list-devices` | `False` | Query and list all connected hardware devices. |

---

## 4. Verification Output Example

```text
=================================================================
⚡ INFINITY PHYSICAL AI — REAL HARDWARE INTEGRATION
=================================================================

[Step 1-2] Selected Pattern: p1
           Commanded Freq : 200.0 Hz | Amp: 0.50 | Dur: 100.0 ms
[Step 3-5] Drive Signal Ready: 4800 samples @ 48000 Hz (Clamped: True)
[Step 6-7] Transmitting physical drive through output device [None]...
[Step 8]   Measuring physical response via input device [None]...
           Sensor capture completed: 4800 physical samples recorded.

[Step 9]   Decoded OrbState Telemetry:
           • Field Strength (RMS) : 0.002
           • Dominant Frequencies : {200.0Hz: 1.2, 400.0Hz: 0.3}
           • Phase Coherence      : 0.950
           • Stability            : 0.980
           • Classified Pattern   : p1 (Expected: p1)

[Step 10]  Feedback & Diagnostics:
           • Frequency Error: 0.00 Hz
           ✅ Resonance confirmed within strict tolerance.

[Step 11]  Telemetry logged -> runs/hardware-runs.jsonl
           Digital Samples -> runs\hw-p1_samples.parquet
```
