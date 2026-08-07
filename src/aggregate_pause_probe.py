#!/usr/bin/env python3
"""Consolidate all pause-probe generations and choose the minimum reliable weight."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from src.pause_probe import select_min_reliable_weight


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("results/pause_probe"))
    parser.add_argument("--manifest", type=Path, default=Path("data/pause_probe/manifest.json"))
    args = parser.parse_args()

    weights = [0.01, 0.05, 0.2, 0.5, 1.0]
    summaries = []
    generations = []
    for weight in weights:
        tag = str(weight).replace(".", "p")
        arm_dir = args.results_dir / f"wp_{tag}"
        summaries.append(json.loads((arm_dir / "summary.json").read_text(encoding="utf-8")))
        generations.extend(_read_jsonl(arm_dir / "generations.jsonl"))
    selected = select_min_reliable_weight(summaries)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    p_max = int(manifest["p_max"])
    payload: dict[str, Any] = {
        "weights_in_ascending_order": weights,
        "probe_summaries": summaries,
        "selection_rule": "smallest weight passing emission reliability; accuracy excluded",
        "selected": selected,
        "p_max": p_max,
        "pause_total_weight_C": (
            float(selected["pause_token_weight"]) * p_max if selected is not None else None
        ),
        "C_rationale": (
            "C = w_p_min * P_max, where P_max is max merged steps in retained Stage 1 times k=8"
            if selected is not None
            else None
        ),
        "all_generations_file": str((args.results_dir / "all_generations.jsonl").resolve()),
        "generation_row_count": len(generations),
    }
    args.results_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl_atomic(args.results_dir / "all_generations.jsonl", generations)
    temporary = (args.results_dir / "track_a_summary.json").with_suffix(f".json.tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, args.results_dir / "track_a_summary.json")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if selected is not None else 2


if __name__ == "__main__":
    raise SystemExit(main())
