"""Load transducer profile and calibration from JSON."""
from __future__ import annotations

import json
from pathlib import Path

from ..signal.transducer import Calibration, Regime, TransducerProfile


def load_profile(path: str | Path) -> TransducerProfile:
    data = json.loads(Path(path).read_text())
    return TransducerProfile(
        name=data["name"],
        kind=data["kind"],
        freq_min_hz=float(data["freq_min_hz"]),
        freq_max_hz=float(data["freq_max_hz"]),
        regime=Regime[data.get("regime", "RESONANT")],
        resonance_hz=tuple(float(x) for x in data.get("resonance_hz", [])),
        anti_resonance_hz=tuple(float(x) for x in data.get("anti_resonance_hz", [])),
        max_current_a=float(data["max_current_a"]),
        max_field_t=float(data["max_field_t"]),
        max_temp_c=float(data["max_temp_c"]),
        max_amp=float(data.get("max_amp", 0.8)),
        max_duty=float(data.get("max_duty", 1.0)),
        max_duration_ms=float(data.get("max_duration_ms", 1000.0)),
        drive_gain_v_per_a=float(data.get("drive_gain_v_per_a", 1.0)),
        phase_offset_rad=float(data.get("phase_offset_rad", 0.0)),
        notes=data.get("notes", ""),
    )


def load_calibration(path: str | Path, profile: TransducerProfile) -> Calibration:
    data = json.loads(Path(path).read_text())
    return Calibration(
        profile=profile,
        measured_current_gain=float(data.get("measured_current_gain", 1.0)),
        measured_field_gain=float(data.get("measured_field_gain", 1.0)),
        measured_sensor_gain=float(data.get("measured_sensor_gain", 1.0)),
        measured_phase_offset_rad=float(data.get("measured_phase_offset_rad", 0.0)),
        calibrated_at=data.get("calibrated_at", "uncalibrated"),
        status=data.get("status", "simulated"),
        notes=data.get("notes", ""),
    )
