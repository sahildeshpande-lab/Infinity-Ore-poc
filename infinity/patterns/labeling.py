"""Labeling rules and audit log."""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from .package import PatternPackage


@dataclass(frozen=True)
class LabelRules:
    edge_amp_ratio: float = 0.9
    edge_duty_ratio: float = 0.9


def label_package(
    pkg: PatternPackage, rules: LabelRules | None = None
) -> PatternPackage:
    rules = rules or LabelRules()
    osc = pkg.pattern.oscillation
    env = pkg.safety
    if (
        osc.amp > env.max_amp
        or osc.duration_ms > env.max_duration_ms
        or osc.duty > env.max_duty
    ):
        return replace(pkg, label="bad_scenario")
    if osc.amp / env.max_amp > rules.edge_amp_ratio:
        return replace(pkg, label="edge_case")
    if osc.duty / env.max_duty > rules.edge_duty_ratio:
        return replace(pkg, label="edge_case")
    return replace(pkg, label="valid")


def audit(path: str, run_id: str, events: list[dict]) -> None:
    record = {
        "run_id": run_id,
        "logged_at": datetime.now(timezone.utc).isoformat(),
        "events": events,
    }
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")
