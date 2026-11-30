# Database Architecture & Schema Specification (`db-architecture-demo.md`)

This document defines the complete production database schema and table architecture for the **Infinity Physical AI Engine (v2.0)**, detailing how **Patterns**, **Runs**, **OrbState Telemetry**, **Digital Samples (Parquet)**, and **Feedback Loops** are stored.

---

## 1. Entity-Relationship (ER) Diagram

```mermaid
erDiagram
    PATTERNS ||--o{ RUNS : "executed in"
    SAFETY_ENVELOPES ||--o{ PATTERNS : "bounds"
    RUNS ||--|| ORB_STATE_TELEMETRY : "decodes to"
    RUNS ||--o{ FEEDBACK_ADJUSTMENTS : "triggers"
    RUNS ||--|| DIGITAL_SAMPLES_STORAGE : "stored as parquet in"

    PATTERNS {
        string pattern_id PK "e.g. p1, p2, p3"
        float freq_hz "Frequency in Hertz"
        float amp "Drive amplitude (voltage/gain)"
        float duration_ms "Signal duration in ms"
        string waveform_type "sine, pulse, sweep, am, fm"
        float initial_phase_rad "Phase offset in radians"
        string safety_envelope_id FK "Reference to safety envelope"
        timestamp created_at "Creation timestamp"
    }

    SAFETY_ENVELOPES {
        string envelope_id PK "e.g. env_default_bench"
        float max_amp "Maximum allowed amplitude (0.8)"
        float max_duration_ms "Maximum drive time (10000 ms)"
        float max_current_a "Current ceiling"
        float max_temp_c "Temperature limit"
    }

    RUNS {
        string run_id PK "UUID or demo-001"
        string pattern_id FK "Commanded pattern ID"
        int sample_rate "e.g. 42000 Hz"
        int sample_count "e.g. 4200 or 8400 samples"
        string classified_pattern "Result from nearest neighbor match"
        boolean match_success "True if classified matches commanded"
        float confidence_score "Scoring metric (0.0 to 1.0)"
        string state_machine_status "IDLE, RUNNING, QUARANTINED, HALTED"
        timestamp executed_at "Execution timestamp"
    }

    ORB_STATE_TELEMETRY {
        string telemetry_id PK "UUID"
        string run_id FK "Reference to run"
        float field_strength "RMS power: A / sqrt(2)"
        float dominant_frequency "Resonance peak in Hz"
        int cycles_k "Cycle counter: f * duration"
        float spectral_peak_magnitude "Hann FFT peak height"
        float phase_coherence "Order parameter: 1.000 for pure tone"
        float stability "Envelope regularity: 1.0 - ripple"
    }

    DIGITAL_SAMPLES_STORAGE {
        string file_id PK "UUID"
        string run_id FK "Reference to run"
        string storage_backend "s3, minio, or local_disk"
        string file_path_uri "s3://infinity-samples/2026/11/run-001.parquet"
        int file_size_bytes "Compressed file size"
        string compression_codec "snappy, zstd"
        int total_sample_points "e.g. 4200"
    }

    FEEDBACK_ADJUSTMENTS {
        string adjustment_id PK "UUID"
        string run_id FK "Reference to run"
        float amp_trim "Corrected amplitude adjustment"
        float freq_correction_hz "Frequency drift compensation"
        string anomaly_flag "null, or saturation, phase_slip"
    }
```

---

## 2. Table-by-Table Technical Breakdown

### Table 1: `safety_envelopes`
Enforces hardware limits before any electrical drive signal is generated.

| Column | Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `envelope_id` | `VARCHAR(32)` | `PRIMARY KEY` | Identifier (e.g. `'default_bench'`). |
| `max_amp` | `REAL` | `NOT NULL, DEFAULT 0.8` | Absolute voltage/gain ceiling. |
| `max_duration_ms` | `REAL` | `NOT NULL, DEFAULT 10000.0` | Maximum continuous drive time. |
| `max_current_a` | `REAL` | `DEFAULT 2.0` | Maximum current ceiling in Amperes. |
| `max_temp_c` | `REAL` | `DEFAULT 65.0` | Hardware coil thermal cutoff. |

---

### Table 2: `patterns` (The Pattern Library)
Stores user-configured pattern definitions.

| Column | Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `pattern_id` | `VARCHAR(32)` | `PRIMARY KEY` | Identifier (e.g. `'p1'`, `'p2'`). |
| `freq_hz` | `REAL` | `NOT NULL` | Commanded frequency (e.g. `100.0`, `200.0`). |
| `amp` | `REAL` | `NOT NULL, CHECK (amp <= 0.8)` | Commanded peak amplitude. |
| `duration_ms` | `REAL` | `NOT NULL` | Signal duration in milliseconds. |
| `waveform_type` | `VARCHAR(16)` | `DEFAULT 'sine'` | Math formula: `'sine'`, `'pulse'`, `'sweep'`. |
| `initial_phase_rad` | `REAL` | `DEFAULT 0.0` | Initial phase $\phi$ in radians. |
| `envelope_id` | `VARCHAR(32)` | `REFERENCES safety_envelopes` | Associated safety envelope. |
| `created_at` | `TIMESTAMP` | `DEFAULT CURRENT_TIMESTAMP` | Record creation time. |

---

### Table 3: `runs` (The Experiment Execution Log)
Tracks every transmission event and classification decision.

| Column | Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `run_id` | `VARCHAR(64)` | `PRIMARY KEY` | Unique ID (e.g. `'run_20261127_001'`). |
| `pattern_id` | `VARCHAR(32)` | `REFERENCES patterns(pattern_id)` | Commanded input pattern. |
| `sample_rate` | `INTEGER` | `NOT NULL` | Audio sampling rate (e.g. `42000`). |
| `sample_count` | `INTEGER` | `NOT NULL` | Total sample count $N = \text{sr} \times T$. |
| `classified_pattern`| `VARCHAR(32)` | `NOT NULL` | Winner identified by nearest neighbor. |
| `match_success` | `BOOLEAN` | `NOT NULL` | `TRUE` if classified equals input pattern. |
| `confidence_score` | `REAL` | `NOT NULL` | Match score ($0.0$ to $1.0$). |
| `state_status` | `VARCHAR(16)` | `NOT NULL` | `IDLE`, `RUNNING`, `QUARANTINED`, `HALTED`. |
| `executed_at` | `TIMESTAMP` | `DEFAULT CURRENT_TIMESTAMP` | Execution timestamp. |

---

### Table 4: `orb_state_telemetry` (Decoded Physical AI Metrics)
Stores the physical properties calculated by `decode_orb_state()`.

| Column | Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `telemetry_id` | `VARCHAR(64)` | `PRIMARY KEY` | UUID. |
| `run_id` | `VARCHAR(64)` | `UNIQUE, REFERENCES runs` | Parent execution run. |
| `field_strength` | `REAL` | `NOT NULL` | RMS energy: $A / \sqrt{2} \approx 0.566$. |
| `dominant_frequency`| `REAL` | `NOT NULL` | Peak FFT frequency in Hertz. |
| `cycles_k` | `INTEGER` | `NOT NULL` | Complete cycles in window ($f \times T$). |
| `spectral_peak` | `REAL` | `NOT NULL` | Unnormalized FFT Hann magnitude ($A \cdot N / 4$). |
| `phase_coherence` | `REAL` | `NOT NULL` | Hilbert phase order parameter ($1.000$ = pure tone). |
| `stability` | `REAL` | `NOT NULL` | Amplitude regularity ($1.0 - \text{ripple}$). |

---

### Table 5: `digital_samples_storage` (Parquet Metadata)
References the high-frequency binary sample files stored in S3 or local disk.

| Column | Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `file_id` | `VARCHAR(64)` | `PRIMARY KEY` | UUID. |
| `run_id` | `VARCHAR(64)` | `UNIQUE, REFERENCES runs` | Associated run. |
| `storage_backend` | `VARCHAR(16)` | `'s3', 'minio', 'local_disk'`| Storage service type. |
| `file_path_uri` | `TEXT` | `NOT NULL` | e.g. `'s3://infinity/runs/run-001.parquet'`. |
| `file_size_bytes` | `INTEGER` | `NOT NULL` | Compressed file size on disk (~15-30 KB). |
| `compression_codec`| `VARCHAR(16)` | `DEFAULT 'snappy'` | Codec used (`snappy`, `zstd`). |
| `total_points` | `INTEGER` | `NOT NULL` | Number of rows inside Parquet table ($4200$). |

---

### Table 6: `feedback_adjustments` (Continuous Feedback Loop)
Captures Step 10 from the architecture: dynamic trims and anomaly tracking.

| Column | Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `adjustment_id` | `VARCHAR(64)` | `PRIMARY KEY` | UUID. |
| `run_id` | `VARCHAR(64)` | `REFERENCES runs` | Associated run. |
| `amp_trim` | `REAL` | `DEFAULT 0.0` | Bounded amplitude trim applied. |
| `freq_correction` | `REAL` | `DEFAULT 0.0` | Measured carrier frequency offset. |
| `anomaly_flag` | `VARCHAR(32)` | `NULLABLE` | `'none'`, `'saturation'`, `'drift'`. |

---

## 3. The Digital Sample Parquet File Schema (`.parquet`)

Each `.parquet` file stores the raw continuous digital arrays as columns:

```
Schema:
├── time_ms: float32          # Milliseconds timestamp from t=0 to t=duration_ms
├── drive_voltage: float32    # Commanded signal array (4,200 points)
└── sensor_voltage: float32   # Measured physical return signal with sensor noise
```

### Python Serialization Snippet (Fast & Zero Database Bloat):
```python
import pyarrow as pa
import pyarrow.parquet as pq

# Pack 4200 float arrays into a Parquet table
table = pa.Table.from_arrays(
    [
        pa.array(time_ms, type=pa.float32()),
        pa.array(drive.samples, type=pa.float32()),
        pa.array(recording, type=pa.float32()),
    ],
    names=["time_ms", "drive_voltage", "sensor_voltage"],
)

# Write to disk or S3 with Snappy compression (takes < 2ms)
pq.write_table(table, "runs/run-001.parquet", compression="snappy")
```

---

## 4. Query Example: Continuous Analysis & Drift Checking

With this schema, checking the project targets ($>80\%$ accuracy, coherence $\ge 0.7$, drift $< 5\%$) is a simple, instant SQL query:

```sql
SELECT 
    r.pattern_id,
    COUNT(r.run_id) AS total_runs,
    AVG(CASE WHEN r.match_success THEN 1.0 ELSE 0.0 END) * 100 AS accuracy_percentage,
    AVG(t.phase_coherence) AS avg_coherence,
    AVG(t.stability) AS avg_stability,
    STDDEV(t.field_strength) / AVG(t.field_strength) * 100 AS amplitude_drift_percentage
FROM runs r
JOIN orb_state_telemetry t ON r.run_id = t.run_id
GROUP BY r.pattern_id;
```
