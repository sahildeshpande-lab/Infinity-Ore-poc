# INFINITY — Continuous Pattern & Digital Sample Architecture (`ARCHITECTURE.md`)

This document is the official architectural memory and technical reference for the **Infinity Physical AI Engine (v2.0)**. It captures the complete 11-step execution flow, continuous analysis pipeline, and the storage strategy for **Patterns** and **Digital Samples**.

---

## 1. The Core 11-Step Flow Diagram

```
[1. User Input] ➔ [2. Pattern Library] ➔ [3. Mathematical Generator] ➔ [4. Create Digital Samples]
       ▲                                                                         │
       │                                                                         ▼
[11. Final Output]  [10. Feedback Loop]  [9. Analyze & Decode]  [8. Measure]  [5. Safety & Bridge]
                                                                                         │
                                                                                         ▼
                                            [7. Physical Field]  [6. Hardware Drive]
```

### Flow Breakdown (1 to 11):
1. **User Input:** Defines pattern parameters: Pattern ID (`p1`), Frequency (`100 Hz`), Amplitude (`0.5`), Duration (`100 ms`), Waveform type (`Sine`), Initial Phase (`0 rad`).
2. **Pattern Library:** Validates parameters and saves them in the catalog with safety envelopes.
3. **Mathematical Generator:** Selects waveform equation (Sine: $x(t) = A\sin(2\pi f t + \phi)$, Pulse, Sweep, AM, FM).
4. **Create Digital Samples:** Generates continuous digital arrays (e.g. $4,200$ to $4,800$ samples @ $42\text{–}48\text{ kHz}$).
5. **Safety Check & Signal Bridge:** Validates $A \le A_{\text{max}}$, duration $\le T_{\text{max}}$, applies calibration trim, and outputs a safe drive signal.
6. **Hardware Drive:** Drives current via Audio Interface (or Serial DAQ) and Drive Amplifier.
7. **Physical EM Field:** Induction coil / solenoid produces electromagnetic oscillation.
8. **Measure the Field:** Sensor (pickup coil / Hall sensor / ADC) records the returning signal.
9. **Analyze & Decode:** DSP pipeline extracts RMS strength, FFT spectrum ($k$ bin index), Hilbert phase coherence, and stability; classifies pattern.
10. **Feedback Loop:** Dynamically trims amplitude, adjusts frequency drift, and flags anomalies.
11. **Final Output to User:** Displays recognized pattern, confidence score, waveform graphs, and logs telemetry.

---

## 2. Storage Strategy: Continuous Analysis & Digital Samples

> **Core Objective:** High-throughput storage of **Patterns** + **Continuous Digital Samples**.

### Is `.parquet` beneficial for continuous pattern analysis?

**YES, ABSOLUTELY.** Storing the raw digital samples in **Apache Parquet (`.parquet`)** is the optimal design choice for continuous analysis:

### Why Parquet is Ideal:
1. **Columnar Compression ($70\%–85\%$ reduction):**
   Continuous digital samples at $42,000\text{ samples/sec}$ generate massive data volumes. Parquet compresses numeric floating-point time-series using dictionary encoding and Snappy/ZSTD compression.
2. **Zero-Copy Memory Loading into NumPy:**
   Parquet formats can be memory-mapped directly into Python arrays via Arrow (`pyarrow`) or Polars, taking **under 5 milliseconds** to read $42,000$ points into NumPy for continuous FFT/coherence analysis.
3. **Prevents Relational Database Collapse:**
   Storing $42,000$ rows per second inside PostgreSQL causes severe index bloat and cache pollution. Offloading sample arrays to `.parquet` files keeps PostgreSQL fast and responsive.

---

## 3. The Two-Tier Storage Architecture

| Data Type | Storage Engine | Schema / Format | Role |
| :--- | :--- | :--- | :--- |
| **Patterns & Metadata** | **PostgreSQL** | Relational SQL Table (`patterns`, `runs`) | Fast indexed queries, pattern lookup, filtering by frequency/strength/stability. |
| **Continuous Digital Samples** | **Parquet on S3 / MinIO** | `runs/{timestamp}_{run_id}.parquet` | Long-term time-series sample arrays, historical playback, deep learning analysis. |

### PostgreSQL Table Schema
```sql
CREATE TABLE patterns (
    id VARCHAR(32) PRIMARY KEY,
    freq_hz REAL NOT NULL,
    amp REAL NOT NULL,
    duration_ms REAL NOT NULL,
    waveform_type VARCHAR(16) DEFAULT 'sine',
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE runs (
    run_id VARCHAR(64) PRIMARY KEY,
    pattern_id VARCHAR(32) REFERENCES patterns(id),
    sample_rate INT NOT NULL,
    sample_count INT NOT NULL,
    strength REAL NOT NULL,
    detected_freq REAL NOT NULL,
    cycles_k INT NOT NULL,
    phase_coherence REAL NOT NULL,
    stability REAL NOT NULL,
    classified VARCHAR(32) NOT NULL,
    parquet_s3_uri TEXT NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);
```

### Parquet Sample Schema (`.parquet`)
```
| time_ms (float32) | drive_voltage (float32) | sensor_voltage (float32) |
|-------------------|-------------------------|--------------------------|
| 0.000             | 0.0000                  | 0.0042                   |
| 0.024             | 0.1234                  | 0.1198                   |
| ... (4200 rows)   | ...                     | ...                      |
```

---

## 4. Targets for Success (Audited Acceptance Criteria)
* **Decoding Accuracy:** $\ge 80\%$ across $\ge 20$ pattern variations.
* **Phase Coherence:** $\ge 0.70$ for valid harmonic signals.
* **Amplitude & Frequency Drift:** $< 5\%$ over $100$ consecutive runs.
