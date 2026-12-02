"""README numbers must come from reports/metrics.txt."""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
METRICS = (ROOT / "reports" / "metrics.txt").read_text(encoding="utf-8")


def test_headline_metrics_match_the_report() -> None:
    fake = re.search(r"FAKE\s+([\d.]+)\s+([\d.]+)", METRICS)
    acc = re.search(r"accuracy\s+([\d.]+)", METRICS).group(1)
    auc = re.search(r"ROC-AUC:\s*(\d\.\d{3})", METRICS).group(1)
    for needle in (acc, fake.group(1), fake.group(2), auc):
        assert needle in README, f"README is missing {needle}; update it from reports/metrics.txt"
