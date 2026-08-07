#!/usr/bin/env python3
"""Derive 1.5B/MATH pause mass, LR compensation, and rerun sanity checks."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
from typing import Any

import yaml


N_REAL_SANITY = 64
NOMINAL_LR = 2e-6


def _load_sanity_runner(repo: Path):
    path = repo / "tests/run_weighted_sft_sanity.py"
    spec = importlib.util.spec_from_file_location("weighted_sft_sanity_runner", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load weighted SFT sanity runner")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.run


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    os.replace(temporary, path)


def _render(payload: dict[str, Any]) -> str:
    selected = payload["probe"]["selected"]
    sanity3 = payload["sanity_checks"]["sanity_3_pause_real_token_gradient"]
    lines = [
        "# 1.5B/MATH pause calibration",
        "",
        "This calibration is specific to Qwen2.5-1.5B-Instruct and full-difficulty MATH.",
        "No 3B/GSM8K calibration value is reused.",
        "",
        "## Probe protocol",
        "",
        f"- Training seeds: {payload['probe']['training_seeds']}.",
        f"- Probe weights: {payload['probe']['weights_in_ascending_order']}.",
        f"- Robust minimum `w_p_min`: **{selected['pause_token_weight']}**.",
        f"- Actual full-data `P_max`: **{payload['p_max']}**.",
        f"- Fixed pause mass `C = w_p_min * P_max`: **{payload['pause_total_weight_C']:.8g}**.",
        "",
        "| w_p | Emission mean [min,max] | pause/k mean [min,max] | Cap activations | Robust? |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in payload["probe"]["per_weight"]:
        emission = row["sample_emission_rate"]
        ratio = row["mean_to_training_k_ratio"]
        lines.append(
            f"| {row['pause_token_weight']} | {emission['mean']:.4f} "
            f"[{emission['min']:.4f},{emission['max']:.4f}] | {ratio['mean']:.4f} "
            f"[{ratio['min']:.4f},{ratio['max']:.4f}] | "
            f"{row['cap_activated_samples_total']} | {row['all_seeds_reliable']} |"
        )
    lines.extend(
        [
            "",
            "## Dilution and LR compensation",
            "",
            f"- Analytic dilution `64/(64+C)`: **{payload['analytic_dilution']:.9f}**.",
            f"- Inverse-dilution LR factor: **{payload['lr_compensation_factor']:.9f}**.",
            f"- Nominal LR: `{payload['nominal_lr']:.9g}`.",
            f"- Required `pause_nll_lrcomp` LR: `{payload['compensated_lr']:.9g}`.",
            "",
            "## Sanity check 3",
            "",
            f"Cross-k relative spread: `{sanity3['cross_k_relative_spread']:.3g}`; "
            f"overall pass: **{sanity3['pass']}**.",
            "",
            "| k | Pause tokens | w_p=C/P | Measured mass | Measured dilution | Analytic match |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for k, row in sanity3["by_k"].items():
        lines.append(
            f"| {k} | {row['n_pause']} | {row['pause_token_weight']:.9g} | "
            f"{row['pause_total_weight']:.9g} | {row['measured_dilution_factor']:.9f} | "
            f"{row['analytic_match_pass']} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--probe-summary", type=Path, required=True)
    parser.add_argument("--length-audit", type=Path, required=True)
    parser.add_argument("--probe-config", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-report", type=Path, required=True)
    args = parser.parse_args()

    probe = json.loads(args.probe_summary.read_text())
    length = json.loads(args.length_audit.read_text())
    protocol = yaml.safe_load(args.probe_config.read_text())
    selected = probe.get("selected")
    if selected is None:
        raise RuntimeError("no pause weight passed the robust multi-seed emission gate")
    p_max = int(length["length_audit"]["p_max"])
    if p_max != int(probe["p_max"]) or p_max != 544:
        raise ValueError("probe and full-data length audits disagree on P_max=544")
    weight = float(selected["pause_token_weight"])
    pause_mass = weight * p_max
    if abs(pause_mass - float(probe["pause_total_weight_C"])) > 1e-9:
        raise ValueError("probe summary contains inconsistent pause mass C")
    rationale = (
        f"1.5B/MATH robust w_p_min={weight:g} across three seeds times "
        f"actual full-data P_max={p_max} at k_max=8 gives C={pause_mass:g}"
    )
    sanity = _load_sanity_runner(args.repo.resolve())(
        args.model, pause_total_weight=pause_mass, c_rationale=rationale
    )
    if not sanity["all_pass"]:
        raise RuntimeError("weighted-SFT sanity checks failed with 1.5B/MATH C")
    analytic_dilution = N_REAL_SANITY / (N_REAL_SANITY + pause_mass)
    factor = 1.0 / analytic_dilution
    payload = {
        "schema_version": 1,
        "student": "Qwen/Qwen2.5-1.5B-Instruct",
        "domain": "MATH full difficulty",
        "probe_protocol": protocol,
        "probe": probe,
        "p_max": p_max,
        "pause_total_weight_C": pause_mass,
        "C_rationale": rationale,
        "n_real_sanity": N_REAL_SANITY,
        "analytic_dilution": analytic_dilution,
        "lr_compensation_factor": factor,
        "nominal_lr": NOMINAL_LR,
        "compensated_lr": NOMINAL_LR * factor,
        "sanity_checks": sanity,
    }
    _write_json_atomic(args.output_json, payload)
    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    args.output_report.write_text(_render(payload), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
