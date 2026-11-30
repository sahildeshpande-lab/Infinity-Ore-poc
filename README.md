# Infinity

Pattern logic -> EM drive -> EM oscillation -> orb state.

## Install

```bash
pip install -r requirements.txt
pip install -e .
```

## Test

```bash
pytest -q
```

## Demo (CLI simulated end-to-end)

```bash
python -m infinity.examples.demo
```

## Interactive Streamlit Web UI

Launch the real-time interactive dashboard:

```bash
streamlit run app.py
```

Features:
- Customize frequencies, amplitudes, and duration for `p1`, `p2`, `p3`.
- Live sample buffer size counter ($N = \text{sr} \times \text{duration}$).
- Real-time time-domain waveform and FFT spectrum plots.
- Decoded `OrbState` telemetry cards (`strength`, `frequency`, `cycles_k`, `stability`, `coherence`).
- Pattern classification scoring matrix and automatic run logger.

## What is real vs simulated

- Software baseline: complete and tested.
- Simulated EM driver/sensor: fully working.
- Real hardware adapters: interfaces and calibration hooks are ready.
- Bench calibration and physical validation: this is the experiment, done on the bench.

---

## Signal Analysis & FFT Bin Index ($k$) Explained

### Intuitive Meaning: What is $k$?

$k$ is the **cycle counter** (also called the frequency bin index).

It answers the question:
> **"How many complete wave cycles occur within the recorded audio window?"**

#### Step 1: Calculate the recording duration
The recording duration $T$ is calculated using the total number of samples ($N$) and the sampling rate ($\text{sr}$):

$$T = \frac{N}{\text{sr}}$$

Given:
* Number of samples: $N = 4200$
* Sampling rate: $\text{sr} = 42000 \text{ samples/second}$

Therefore:
$$T = \frac{4200}{42000} = 0.1 \text{ seconds (100 ms)}$$

#### Step 2: Identify the sine wave frequency
For an example drive frequency:
$$f = 200 \text{ Hz}$$

This means the sine wave completes $200$ cycles per second.

#### Step 3: Calculate the number of complete cycles ($k$)
The number of complete cycles within the recording window is:
$$k = f \times T$$

Substituting the values:
$$k = 200 \times 0.1 = \mathbf{20 \text{ cycles}}$$

#### Final Result
$$k = 20$$

This means that a $200\text{ Hz}$ sine wave completes exactly **$20$ full cycles** within the $100\text{ ms}$ buffer window, placing the maximum FFT energy peak directly at bin index $k = 20$.

For complete mathematical derivations of all metrics (`strength`, `dominant_freqs`, `phase_coherence`, `stability`), see [Formula.md](file:///c:/Users/Solace/Documents/Inifinity-one/Formula.md).
