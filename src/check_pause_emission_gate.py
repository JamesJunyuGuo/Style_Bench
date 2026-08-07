#!/usr/bin/env python3
"""Fail closed unless a single pause-emission diagnostic is reliable."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def formal_gate_passes(summary: dict[str, Any]) -> bool:
    """Recompute the formal reliability gate instead of trusting one flag."""

    return (
        float(summary["sample_emission_rate"]) >= 0.95
        and 0.75 <= float(summary["mean_to_training_k_ratio"]) <= 1.25
        and int(summary["cap_activated_samples"]) == 0
        and bool(summary.get("reliable_emission", False))
    )


def diagnostic_gate_passes(summary: dict[str, Any], *, min_emitting_samples: int = 5) -> bool:
    """Detect material recovery from zero without claiming formal reliability."""

    sample_count = int(summary["sample_count"])
    emitted_samples = round(float(summary["sample_emission_rate"]) * sample_count)
    return emitted_samples >= min_emitting_samples and int(summary["cap_activated_samples"]) == 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--mode", choices=("diagnostic", "formal"), default="formal")
    args = parser.parse_args()

    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    if args.mode == "diagnostic":
        passed = diagnostic_gate_passes(summary)
        rule = "at least 5 emitting samples and zero cap activations"
    else:
        passed = formal_gate_passes(summary)
        rule = "emission rate >=0.95, pause/k in [0.75,1.25], zero cap activations"
    report = {
        "source_summary": str(args.summary.resolve()),
        "mode": args.mode,
        "rule": rule,
        "sample_emission_rate": float(summary["sample_emission_rate"]),
        "mean_to_training_k_ratio": float(summary["mean_to_training_k_ratio"]),
        "cap_activated_samples": int(summary["cap_activated_samples"]),
        "gate_passed": passed,
    }
    print(json.dumps(report, indent=2))
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
