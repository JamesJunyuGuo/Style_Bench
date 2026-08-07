#!/usr/bin/env python3
"""Validate Addendum-C artifacts and write the frozen Phase-A draft for review."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from src.prepare_phase_a_math import _canonical_question


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _digest(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    os.replace(temporary, path)


def validate(repo: Path) -> dict[str, Any]:
    traces = _read_jsonl(repo / "data/stage1_math_full/retained_traces.jsonl")
    signals = _read_jsonl(
        repo / "data/stage1b_signals_qwen25_1p5b_math/signals_qwen25_1p5b_math.jsonl"
    )
    signal_summary = json.loads(
        (repo / "data/stage1b_signals_qwen25_1p5b_math/summary.json").read_text()
    )
    length = json.loads(
        (repo / "results/phase_a_1p5b_math/length_and_dev.json").read_text()
    )
    calibration = json.loads(
        (repo / "results/phase_a_1p5b_math/calibration.json").read_text()
    )
    reference = json.loads(
        (repo / "results/phase_a_1p5b_math/reference_mt4096.json").read_text()
    )
    excess = json.loads(
        (repo / "results/phase_a_1p5b_math/excess_nll_sign_audit.json").read_text()
    )
    train_manifest = json.loads(
        (repo / "data/phase_a_1p5b_math/train_standard_4096_manifest.json").read_text()
    )
    dev = _read_jsonl(repo / "data/phase_a_1p5b_math/dev_math_500.jsonl")
    math500 = _read_jsonl(repo / "data/setting_scan_math500/test_math500_500.jsonl")
    common_config = yaml.safe_load((repo / "configs/sft_common.yaml").read_text())

    trace_ids = [row["problem_id"] for row in traces]
    signal_ids = [row["problem_id"] for row in signals]
    if len(traces) != 6434 or len(set(trace_ids)) != 6434:
        raise ValueError("retained teacher traces are not exactly 6434 unique rows")
    if signal_ids != trace_ids:
        raise ValueError("signal rows do not exactly match trace order and IDs")
    if any(row.get("status") != "ok" for row in signals):
        raise ValueError("at least one signal row failed")
    for row in signals:
        expected = max(1, math.ceil(0.25 * int(row["n_steps"])))
        for field in (
            "selected_step_indices_nll",
            "selected_step_indices_excess",
            "selected_step_indices_depth",
        ):
            indices = row[field]
            if len(indices) != expected or len(set(indices)) != expected:
                raise ValueError(f"{row['problem_id']}: invalid {field} selection count")
        if row["sequence_length_student"] > 4096 or row["sequence_length_14b"] > 4096:
            raise ValueError(f"{row['problem_id']}: signal scoring exceeded 4096")
        if (
            row["overlapping_source_span_token_count_student"] != 0
            or row["overlapping_source_span_token_count_14b"] != 0
        ):
            raise ValueError(f"{row['problem_id']}: overlapping scored step spans")
    if (
        signal_summary["successful_problem_count"] != 6434
        or signal_summary["failed_problem_count"] != 0
        or signal_summary["student_label"] != "1p5b"
        or signal_summary["max_length"] != 4096
    ):
        raise ValueError("signal summary does not describe the frozen 1.5B/MATH run")

    length_audit = length["length_audit"]
    if (
        length_audit["p_max"] != 544
        or length_audit["common_overlength_count"] != 0
        or length_audit["max_length"] != 4096
    ):
        raise ValueError("training-length gate did not pass at 4096")
    if (
        train_manifest["train_count"] != 6434
        or train_manifest["overlength_excluded_count"] != 0
        or train_manifest["max_length"] != 4096
    ):
        raise ValueError("standard training data did not retain all traces at 4096")

    dev_questions = {_canonical_question(row["question"]) for row in dev}
    test_questions = {_canonical_question(row["question"]) for row in math500}
    train_questions = {_canonical_question(row["question"]) for row in traces}
    if (
        len(dev) != 500
        or len(dev_questions) != 500
        or dev_questions & test_questions
        or dev_questions & train_questions
    ):
        raise ValueError(
            "frozen dev is not 500 unique questions disjoint from train and MATH-500"
        )
    dev_ids = [row["problem_id"] for row in dev]
    if _digest(dev_ids) != length["dev_problem_id_sha256"]:
        raise ValueError("frozen dev ID digest changed")

    if not calibration["sanity_checks"]["all_pass"]:
        raise ValueError("weighted-SFT sanity checks did not all pass")
    if not reference["truncation"]["all_arms_below_2pct"]:
        raise ValueError("4096 reference truncation gate failed")
    if common_config["data"]["max_length"] != 4096:
        raise ValueError("shared SFT max_length is not 4096")
    if common_config["data"]["truncation"] != "error":
        raise ValueError("shared SFT truncation is not error")
    if common_config["data"]["pad_mode"] != "no_padding":
        raise ValueError("shared SFT pad mode is not no_padding")

    boxed = excess["boxed_format_breakdown"]
    global_pattern = excess["scoring_audit"]["global_pattern"]
    return {
        "schema_version": 1,
        "all_prerequisites_passed": True,
        "phase_a_started": False,
        "trace_count": len(traces),
        "trace_id_sha256": _digest(trace_ids),
        "length_audit": length_audit,
        "train_manifest": train_manifest,
        "dev": {
            "count": len(dev),
            "seed": length["dev_seed"],
            "problem_id_sha256": length["dev_problem_id_sha256"],
            "level_counts": dict(sorted(Counter(row["level"] for row in dev).items())),
            "math500_question_overlap_count": 0,
            "training_question_overlap_count": 0,
            "collision_normalization": length["dev_overlap_normalization"],
            "repair": length["dev_repair"],
        },
        "signals": signal_summary,
        "excess_nll": {
            "global_spearman_student_reference": global_pattern["spearman_3b_14b"],
            "median_within_trace_spearman": global_pattern["within_trace_spearman"]["p50"],
            "median_top_quarter_overlap": global_pattern["top_quarter_overlap_fraction"]["p50"],
            "rendered_text_identical": excess["scoring_audit"]["full_input_diff"][
                "rendered_text_identical"
            ],
            "input_ids_identical": excess["scoring_audit"]["full_input_diff"][
                "input_ids_identical"
            ],
            "groups": boxed["groups"],
        },
        "calibration": {
            key: calibration[key]
            for key in (
                "p_max",
                "pause_total_weight_C",
                "C_rationale",
                "analytic_dilution",
                "lr_compensation_factor",
                "nominal_lr",
                "compensated_lr",
            )
        },
        "probe_selected": calibration["probe"]["selected"],
        "reference": reference,
        "shared_config": common_config,
    }


def render_addendum(payload: dict[str, Any]) -> str:
    length = payload["length_audit"]
    calibration = payload["calibration"]
    reference_cell = payload["reference"]["cell"]
    delta = reference_cell["standard_minus_base"]
    excess = payload["excess_nll"]
    probe = payload["probe_selected"]
    lines = [
        "# DRAFT — Phase A on Qwen2.5-1.5B-Instruct / MATH-500",
        "",
        "> Awaiting user confirmation. This document does not authorize or launch Phase A.",
        "",
        "## 1. Selection and scope",
        "",
        "The selected cell is Qwen2.5-1.5B-Instruct trained on retained full-difficulty",
        "MATH traces and evaluated in-domain on MATH-500. It was selected by the",
        "predeclared eligible-cell priority and largest qualified standard-minus-base",
        "gain (+5.32 pp in the powered selection scan). The 0.5B/MATH cell remains",
        "indeterminate because of truncation and is deferred to the Phase-B inverted-U",
        "study; it does not block Phase A. It is a required turning-point measurement",
        "after Phase A, not merely an optional low-end anchor.",
        "",
        "Phase B remains unauthorized.",
        "",
        "## 2. Recalibrated prerequisites",
        "",
        f"- Retained training traces: **{payload['trace_count']}**; no 4096-token exclusion.",
        f"- Actual maximum standard / uniform-k8 / top-quarter-k8 lengths: "
        f"**{length['arms']['standard']['maximum']} / "
        f"{length['arms']['pause_uniform_k8']['maximum']} / "
        f"{length['arms']['top_quarter_k8']['maximum']}** tokens.",
        f"- `max_steps={length['max_n_steps']}`, so actual `P_max={length['p_max']}`.",
        f"- Frozen MATH dev: 500 problems, seed {payload['dev']['seed']}, "
        f"ID SHA256 `{payload['dev']['problem_id_sha256']}`, level counts "
        f"`{payload['dev']['level_counts']}`, retained-train overlap 0, MATH-500 overlap 0.",
        f"- Signals: {payload['signals']['successful_problem_count']}/"
        f"{payload['signals']['input_problem_count']} successful; selection is always "
        "`max(1, ceil(0.25*n_steps))`.",
        f"- Signal input text/token IDs identical across 1.5B and 14B: "
        f"{excess['rendered_text_identical']}/{excess['input_ids_identical']}.",
        f"- Excess-NLL global Spearman {excess['global_spearman_student_reference']:.4f}; "
        f"median within-trace Spearman {excess['median_within_trace_spearman']:.4f}.",
        f"- Robust emission minimum: `w_p_min={probe['pause_token_weight']}`.",
        f"- `C={calibration['pause_total_weight_C']:.8g}`; analytic dilution "
        f"`{calibration['analytic_dilution']:.9f}`.",
        f"- LR compensation factor `{calibration['lr_compensation_factor']:.9f}`; "
        f"`pause_nll_lrcomp` LR `{calibration['compensated_lr']:.9g}`.",
        "- All three weighted-SFT sanity checks pass with runtime `no_padding` and",
        "  `torch.float32` loss masks; sanity #3 passes across k=2/4/8.",
        "",
        "## 3. 4096 base/standard reference",
        "",
        "Both arms use `max_new_tokens=4096`. Standard is newly trained with",
        "`max_length=4096`, `truncation=error`, all 6434 traces, full FT, LR 2e-6,",
        "114 optimizer steps, global batch 64, constant schedule, and zero warmup.",
        f"Across three seeds x five samples/problem on complete MATH-500: base "
        f"**{100 * reference_cell['base']['accuracy']:.2f}%**, standard "
        f"**{100 * reference_cell['standard']['accuracy']:.2f}%**, delta "
        f"**{100 * delta['point_difference']:+.2f} pp** (95% CI "
        f"**[{100 * delta['ci95_low']:+.2f}, {100 * delta['ci95_high']:+.2f}] pp**).",
        "The 114-step reference is descriptive until this draft is approved; the effective-",
        "epoch correction below means it does not freeze the final Phase-A duration. No",
        "pause comparison has been run.",
        "",
        "## 4. Frozen Phase-A execution after approval",
        "",
        "1. Use run seeds `20260802` and `20260803` for every arm. Base uses the one",
        "   untrained checkpoint with both evaluation seeds; every trained arm uses",
        "   independent training seeds.",
        "2. First sweep `standard` at `{114,228,342}` optimizer steps, fixed LR 2e-6 and",
        "   two seeds on frozen dev. These are approximately `{1.13,2.27,3.40}` effective",
        "   epochs on 6434 traces, versus 2.48 effective epochs for the old 114-step/2941-",
        "   trace setting. Select highest pooled dev accuracy; exact ties choose fewer steps.",
        "3. Use all 6434 traces, full FT, nominal LR 2e-6, the selected shared optimizer-",
        "   step count, global batch 64, constant scheduler, zero warmup, max_length 4096,",
        "   `truncation=error`, and `no_padding` for every trained arm.",
        "4. On frozen dev only, sweep `k in {2,4,8}` on `pause_uniform` (two seeds) and",
        "   select one shared k. Every placement arm uses that same k.",
        "5. On frozen dev only, sweep `lambda in {2,4,8}` on `reweight_nll` (two seeds).",
        "   MATH-500, MMLU, and IFEval never select k or lambda.",
        f"6. Every pause sequence receives fixed total supervised pause mass "
        f"`C={calibration['pause_total_weight_C']:.8g}` with per-token `w_p=C/P`.",
        "7. Run mandatory arms `base`, `standard`, `reweight_nll`, `pause_uniform`,",
        "   `pause_random`, `pause_nll`, `pause_excess`, and `pause_depth`, all at two",
        "   seeds. Also run separately labelled `pause_nll_lrcomp` at LR "
        f"`{calibration['compensated_lr']:.9g}`; it does not replace nominal `pause_nll`.",
        "8. Within each comparison, every arm uses max_new_tokens 4096 and the same",
        "   sampling protocol. Record correct/wrong/unparseable/truncated, token counts,",
        "   pause emission and consecutive-32 cap activations.",
        "",
        "## 5. Evaluation roles and ordered gates",
        "",
        "- In-domain: complete MATH-500, five samples/problem.",
        "- Transfer: the frozen GSM8K-400 subset, three samples/problem.",
        "- Negative control: MMLU, reported separately.",
        "- Regression guard: IFEval, reported separately.",
        "",
        "First confirm `standard > base` with a paired problem-bootstrap 95% CI whose",
        "lower bound is strictly positive on the two common Phase-A seeds. If this",
        "precondition fails, stop and report a setting/precondition failure without a",
        "pause-hypothesis conclusion. Only if it passes, test whether any `pause_*` arm",
        "beats `standard`. If none does, report the null and stop. Even if both gates pass,",
        "Phase B still requires explicit approval.",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--validation-json", type=Path, required=True)
    parser.add_argument("--addendum", type=Path, required=True)
    args = parser.parse_args()
    payload = validate(args.repo.resolve())
    _write_json_atomic(args.validation_json, payload)
    args.addendum.parent.mkdir(parents=True, exist_ok=True)
    args.addendum.write_text(render_addendum(payload), encoding="utf-8")
    print(json.dumps({"validation": str(args.validation_json), "addendum": str(args.addendum)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
