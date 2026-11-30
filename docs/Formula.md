# INFINITY — Developer & Team Lead Guide to System Metrics (`Formula.md`)

This guide explains how all output numbers in the **Infinity Physical AI Engine** are calculated, what inputs affect them, and how to explain them to a team lead or software developer without needing a physics degree.

---

## 1. High-Level Architecture (The 10-Second Pitch)

Think of this engine like a digital audio processing (DSP) pipeline:
1. **User inputs a frequency** (e.g., $200\text{ Hz}$) with default amplitude ($A = 0.8$) and duration ($100\text{ ms}$).
2. **Drive Generator** creates a wave array of $4,200$ numeric points.
3. **Safety Engine** confirms current/voltage limits are not exceeded (`ok=True`).
4. **Sensor / Decoder** analyzes the wave array to extract 4 metrics (`strength`, `frequency`, `coherence`, `stability`).
5. **Pattern Classifier** compares the detected frequency to a database of patterns and finds the closest match (`Classified: p1`).

```mermaid
flowchart LR
    A["User Inputs (freq=200 Hz, amp=0.8)"] --> B["Safety Envelope (Max Amp <= 0.8)"]
    B --> C["Signal Generator (4200 samples)"]
    C --> D["Sensor Recording (Simulated EM)"]
    D --> E["decode_orb_state()"]
    E --> F["strength: 0.566"]
    E --> G["dominant_freqs: 200Hz (840.1)"]
    E --> H["phase_coherence: 1.000"]
    E --> I["stability: 0.988"]
    G --> J["classify_pattern() -> p1"]
```

---

## 2. Input-to-Output Dependency Matrix (What Affects What?)

When your team lead asks: *"If I tweak X, what numbers change?"* — use this reference table:

| Input Parameter | Value in Your Run | What Output Metrics It Directly Controls | What Happens If You Change It |
| :--- | :---: | :--- | :--- |
| **`amp` (Peak Amplitude)** | `0.8` | • **`strength`**<br>• **Peak Height** in `dominant_freqs`<br>• **`stability`** denominator | If doubled ($1.6$), `strength` doubles. If reduced to $0.4$, `strength` halves to $0.283$. (Capped at $0.8$ by safety). |
| **`freq_hz` (Frequency)** | `200.0` | • **`dominant_freqs`** key ($200.0\text{ Hz}$)<br>• **Cycle count $k$** ($20$ cycles)<br>• **`Classified`** pattern | Changing to $300\text{ Hz}$ changes bin to $k=30$ and classification to `p2`. |
| **`duration_ms`** | `100.0` | • Total sample count $N$ ($4,200$ samples)<br>• **Peak Height** in `dominant_freqs` | Longer duration = more samples = higher FFT peak height and finer frequency resolution. |
| **`sr` (Sample Rate)** | `42,000` | • Total sample count $N$<br>• Frequency bin step size ($10\text{ Hz}$) | Standard audio/sensor sampling fidelity. |
| **Sensor Noise** ($\sigma$) | `0.01` | • **`stability`** ($0.988$ vs $1.000$)<br>• Peak noise offset ($+0.1$) | If zero noise, `stability = 1.000`. More noise = lower stability. |

---

## 3. Step-by-Step Breakdown of Every Output Line

### Output Line 1: `Drive: 4200 samples, sr=42000, ok=True`

#### Where does `4200 samples` come from?
* **Software Formula:**
  $$\text{Sample Count } (N) = \text{Duration (seconds)} \times \text{Sample Rate (samples/second)}$$
* **Your Numbers:**
  $$N = 0.100\text{ seconds} \times 42000\text{ samples/sec} = \mathbf{4200\text{ samples}}$$
* **Code Reference:** `infinity/signal/waveforms.py:16`
  ```python
  n = int(sr * (params.duration_ms / 1000.0))  # 42000 * 0.1 = 4200
  ```

#### Where does `ok=True` come from?
* The driver checks [infinity/patterns/model.py](file:///c:/Users/Solace/Documents/Inifinity-one/infinity/patterns/model.py#L56):
  ```python
  SafetyEnvelope(max_amp=0.8, max_duration_ms=10000.0)
  ```
  Since your wave's amplitude is $0.8 \le 0.8$ and duration is $100\text{ ms} \le 10000\text{ ms}$, the safety check passes without clipping.

---

### Output Line 2: `strength = 0.566`

#### Software Meaning (Effective Volume / RMS)
A wave swings between $+0.8$ and $-0.8$. If you calculate a normal arithmetic average, you get $0.0$ because positive and negative cancel out. 

To measure the **actual usable energy/volume**, software uses **RMS (Root Mean Square)**: square every sample (making them all positive), take the mean, and then take the square root.

#### The Quick Rule for Developers
For any standard sine wave:
$$\text{RMS Strength} = \frac{\text{Peak Amplitude}}{\sqrt{2}} \approx \frac{\text{Amplitude}}{1.4142}$$

#### The Calculation for Your Run
$$\text{strength} = \frac{0.8}{1.41421356} = 0.56568... \approx \mathbf{0.566}$$

#### Code Reference
In [infinity/orb/decode.py](file:///c:/Users/Solace/Documents/Inifinity-one/infinity/orb/decode.py#L27):
```python
field_strength = float(np.sqrt(np.mean(x ** 2)))
```

> **Developer takeaway:** If your team lead asks *"Why isn't strength 0.8?"*, reply: **"0.8 is the peak spike, but 0.566 is the continuous effective energy delivered (the standard RMS value)."**

---

### Output Line 3: `dominant_freqs = {200.0: 840.1}`

This contains two values: the detected pitch (**$200.0\text{ Hz}$**) and its peak spectral magnitude (**$840.1$**).

#### A. Where does `200.0 Hz` come from? (The Cycle Counter $k$)
The Fast Fourier Transform (FFT) converts $4,200$ time samples into frequency "bins" (array buckets indexed by $k = 0, 1, 2, 3 \dots$).

1. **Window Duration:**
   $$T = \frac{4200 \text{ samples}}{42000 \text{ samples/sec}} = 0.100 \text{ seconds}$$
2. **Cycle Count ($k$):**
   In $0.1$ seconds, a $200\text{ Hz}$ wave completes:
   $$k = 200 \text{ cycles/sec} \times 0.1 \text{ sec} = \mathbf{20 \text{ complete cycles}}$$
3. **Bin to Frequency Conversion:**
   Each bin in the array represents a $10\text{ Hz}$ step ($\frac{42000}{4200} = 10\text{ Hz}$).
   $$\text{Detected Frequency} = k \times 10\text{ Hz} = 20 \times 10 = \mathbf{200.0\text{ Hz}}$$

#### B. Where does `840.1` come from? (Peak Magnitude)
When FFT analyzes a windowed wave, the peak height formula for a Hann-windowed signal is:
$$\text{Theoretical Peak} = \text{Amplitude} \times \frac{\text{Total Samples}}{4}$$

Substitute your numbers:
$$\text{Theoretical Peak} = 0.8 \times \frac{4200}{4} = 0.8 \times 1050 = \mathbf{840.0}$$

The extra **$+0.1$** comes from simulated thermal/sensor background noise added to the signal.

#### Code Reference
In [infinity/orb/decode.py](file:///c:/Users/Solace/Documents/Inifinity-one/infinity/orb/decode.py#L29-L33):
```python
window = np.hanning(n)                           # Smooths the edges
spectrum = np.abs(np.fft.rfft(x * window))       # Computes energy at each bin k
freqs = np.fft.rfftfreq(n, 1.0 / sr)             # Bin index to Hz mapping
peaks, props = find_peaks(spectrum, height=0.1 * spectrum.max())
```

---

### Output Line 4: `phase_coherence = 1.000`

#### Software Meaning (Signal Purity / No Pitch Drift)
Phase coherence checks if the wave is a **pure, unbroken tone** or a noisy, wobbling mess.
* Think of a musician playing a flute: if their breath is steady, the sound wave's phase advances like clockwork ($1.000$).
* If their breath stutters or the frequency jumps randomly, the phase drifts and coherence drops toward $0.0$.

#### Why is it exactly `1.000` in your run?
The signal was generated by a pure mathematical sine formula without pitch jumps. Once the expected constant rotation speed is subtracted, the phase deviation is zero across all $4,200$ samples:
$$\text{deviation} = 0.0 \implies \text{coherence} = \mathbf{1.000} \text{ (100% Phase Locked)}$$

#### Code Reference
In [infinity/orb/decode.py](file:///c:/Users/Solace/Documents/Inifinity-one/infinity/orb/decode.py#L46-L52):
```python
analytic = hilbert(x)
phase = np.unwrap(np.angle(analytic))
phase_detrend = phase - np.linspace(phase[0], phase[-1], n)  # Subtract steady carrier ramp
phase_coherence = float(np.abs(np.mean(np.exp(1j * phase_detrend))))
```

---

### Output Line 5: `stability = 0.988`

#### Software Meaning (Volume Flatness / Ripple Detector)
Stability checks whether the signal's **volume envelope is flat** or if it is trembling, decaying, or pulsing.
* A constant DC amplitude with zero ripple would be $1.000$ ($100\%$ steady).
* Real sensors introduce slight noise jitter, causing tiny volume ripples.

#### The Simple Math
$$\text{stability} = 1.0 - \frac{\text{Ripple (Standard Deviation)}}{\text{Average Volume (Mean)}}$$

From your run:
* **Average Volume ($\mu$):** $0.800$ (your wave's amplitude)
* **Sensor Noise Ripple ($\sigma$):** $\approx 0.0096$ (from simulated sensor noise $\sigma_{\text{noise}} = 0.01$)
* **Ratio:** $\frac{0.0096}{0.800} \approx 0.012$ ($1.2\%$ fluctuation)

$$\text{stability} = 1.0 - 0.012 = \mathbf{0.988} \quad (\mathbf{98.8\%} \text{ amplitude stability})$$

#### Code Reference
In [infinity/orb/decode.py](file:///c:/Users/Solace/Documents/Inifinity-one/infinity/orb/decode.py#L55-L60):
```python
envelope = np.abs(analytic)
mean_env = float(envelope.mean())
stability = float(1.0 - envelope.std() / mean_env)
stability = max(0.0, min(1.0, stability))
```

---

### Output Line 6: `Classified: p1`

#### Software Meaning (Nearest-Neighbor Database Lookup)
The classification algorithm compares the detected frequency ($200.0\text{ Hz}$) against candidate pattern definitions stored in memory.

#### Decision Table

| Pattern ID | Target Frequency | Detected Frequency | Distance / Error | Inside Tolerance ($\le 10\text{ Hz}$)? | Match Score | Result |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`p1`** | **`200 Hz`** | **`200.0 Hz`** | **`0.0 Hz`** | **YES** | **`1.000` (100%)** | **SELECTED** |
| `p2` | `300 Hz` | `200.0 Hz` | `100.0 Hz` | NO | `0.000` | Rejected |
| `p3` | `400 Hz` | `200.0 Hz` | `200.0 Hz` | NO | `0.000` | Rejected |

#### Code Reference
In [infinity/orb/decode.py](file:///c:/Users/Solace/Documents/Inifinity-one/infinity/orb/decode.py#L72-L88):
```python
# Calculates error between detected peak and known pattern frequency:
dist = abs(closest - target)
if dist <= tol_hz:
    score = 1.0 - dist / tol_hz   # Score 1.0 = exact match
```

---

## 4. Cheat Sheet for Team Lead Questions

### Q1: "Why does the console print 0.566 when the code set amplitude = 0.8?"
> **Answer:** "Amplitude $0.8$ is the instantaneous peak spike. The system logs RMS (Root Mean Square), which measures effective power. For a sine wave, $\text{RMS} = \frac{\text{Peak}}{\sqrt{2}} = \frac{0.8}{1.414} = 0.566$."

### Q2: "What is 840.1 in dominant_freqs?"
> **Answer:** "It is the unnormalized peak energy returned by the FFT. For $4,200$ samples at amplitude $0.8$ through a standard Hann window, the theoretical peak is $\frac{0.8 \times 4200}{4} = 840.0$. The extra $+0.1$ is background sensor noise."

### Q3: "What is k and why is it 20?"
> **Answer:** "$k$ is the cycle counter in the FFT buffer. In our $100\text{ ms}$ window, a $200\text{ Hz}$ wave makes exactly $20$ full cycles ($200 \times 0.1 = 20$). So bin index $20$ lights up with the highest energy."

### Q4: "Why is stability 0.988 instead of 1.000?"
> **Answer:** "Our sensor simulation models real-world hardware by injecting a tiny Gaussian noise floor ($\sigma = 0.01$). This creates a $1.2\%$ ripple on the volume envelope, yielding $1.0 - 0.012 = 0.988$ ($98.8\%$ stability)."

### Q5: "If we change the input frequency to 300 Hz, what changes?"
> **Answer:**
> * `strength` stays **0.566** (frequency does not change RMS volume).
> * `k` becomes **30** ($300 \times 0.1$).
> * `dominant_freqs` reports **{300.0: 840.1}**.
> * `Classified` becomes **p2**.
