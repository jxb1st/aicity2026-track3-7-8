"""Thread-safe cost tracker with per-item and per-run hard caps.

The per-run total is persisted to disk between calls so that an inference
job killed and restarted continues to enforce the cap (e.g. a $200 budget
isn't reset to 0 just because the job got requeued).
"""
from __future__ import annotations
import json
import threading
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class CostMeter:
    per_item_cap_usd: float
    per_run_cap_usd: float
    persist_path: Path | None = None
    run_total_usd: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __post_init__(self):
        if self.persist_path is not None and self.persist_path.is_file():
            try:
                payload = json.loads(self.persist_path.read_text())
                self.run_total_usd = float(payload.get("run_total_usd", 0.0))
            except (json.JSONDecodeError, ValueError):
                # Corrupt persist file → start from 0, no big deal
                self.run_total_usd = 0.0

    def can_spend(
        self,
        item_spent_so_far_usd: float,
        projected_step_usd: float,
    ) -> tuple[bool, str]:
        """Pre-flight check. Returns (allowed, reason_if_denied)."""
        with self._lock:
            if item_spent_so_far_usd + projected_step_usd > self.per_item_cap_usd:
                return False, "item_cap"
            if self.run_total_usd + projected_step_usd > self.per_run_cap_usd:
                return False, "run_cap"
        return True, ""

    def record(self, usd: float) -> float:
        """Add to run total and persist. Returns new run total."""
        with self._lock:
            self.run_total_usd += usd
            new_total = self.run_total_usd
            if self.persist_path is not None:
                try:
                    self.persist_path.parent.mkdir(parents=True, exist_ok=True)
                    self.persist_path.write_text(
                        json.dumps({"run_total_usd": new_total})
                    )
                except OSError:
                    pass
        return new_total
