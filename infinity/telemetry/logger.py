"""6-step run logger."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


class RunLogger:
    def __init__(self, run_dir: str | Path):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)

    def log_run(
        self,
        run_id: str,
        setup: dict,
        input_pattern: str,
        expected: str,
        observed: str,
        labels: list[str],
        notes: str = "",
    ) -> Path:
        record = {
            "run_id": run_id,
            "logged_at": datetime.now(timezone.utc).isoformat(),
            "setup": setup,
            "input_pattern": input_pattern,
            "expected": expected,
            "observed": observed,
            "labels": labels,
            "notes": notes,
        }
        path = self.run_dir / f"{run_id}.json"
        path.write_text(json.dumps(record, indent=2))
        return path
