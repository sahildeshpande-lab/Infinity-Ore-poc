"""Assemble pattern + safety + label into a single serializable package."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

from .model import (
    Label,
    OscillationParams,
    Pattern,
    SafetyEnvelope,
    VALID_LABELS,
)


@dataclass(frozen=True)
class PatternPackage:
    pattern: Pattern
    safety: SafetyEnvelope
    label: Label = "valid"
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.label not in VALID_LABELS:
            raise ValueError(f"invalid label: {self.label}")

    def to_dict(self) -> dict:
        return {
            "pattern": {
                "pattern_id": self.pattern.pattern_id,
                "oscillation": asdict(self.pattern.oscillation),
                "tags": list(self.pattern.tags),
            },
            "safety": asdict(self.safety),
            "label": self.label,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PatternPackage":
        osc_d = dict(d["pattern"]["oscillation"])
        osc = OscillationParams(**osc_d)
        pattern = Pattern(
            pattern_id=d["pattern"]["pattern_id"],
            oscillation=osc,
            tags=tuple(d["pattern"].get("tags", [])),
        )
        safety = SafetyEnvelope(**d["safety"])
        return cls(
            pattern=pattern,
            safety=safety,
            label=d.get("label", "valid"),
            metadata=d.get("metadata", {}),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    @classmethod
    def from_json(cls, s: str) -> "PatternPackage":
        return cls.from_dict(json.loads(s))


def assemble(
    pattern: Pattern,
    safety: SafetyEnvelope,
    label: Label = "valid",
    metadata: dict | None = None,
) -> PatternPackage:
    return PatternPackage(
        pattern=pattern,
        safety=safety,
        label=label,
        metadata=metadata or {},
    )
