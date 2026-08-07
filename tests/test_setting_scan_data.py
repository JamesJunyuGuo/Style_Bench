import json

import pandas as pd

from src.prepare_setting_scan_data import prepare_train, proportional_level_counts


def test_proportional_level_counts_sum_and_cover_levels():
    counts = proportional_level_counts(
        {"Level 1": 437, "Level 2": 894, "Level 3": 1131, "Level 4": 1214, "Level 5": 1324},
        total=400,
    )
    assert counts == {
        "Level 1": 35,
        "Level 2": 72,
        "Level 3": 90,
        "Level 4": 97,
        "Level 5": 106,
    }
    assert sum(counts.values()) == 400


def test_prepare_train_records_and_excludes_overlength_rows(tmp_path):
    traces = tmp_path / "traces.jsonl"
    rows = [
        {
            "problem_id": "keep",
            "level": "Level 1",
            "subject": "Algebra",
            "question": "q1",
            "trace_text": "a1",
            "sft_standard_token_length": 2048,
        },
        {
            "problem_id": "drop",
            "level": "Level 5",
            "subject": "Geometry",
            "question": "q2",
            "trace_text": "a2",
            "sft_standard_token_length": 2049,
        },
    ]
    traces.write_text("".join(json.dumps(row) + "\n" for row in rows))
    output = tmp_path / "train.parquet"

    manifest = prepare_train(traces, output, max_length=2048)

    assert manifest["retained_trace_count_before_length_filter"] == 2
    assert manifest["train_count"] == 1
    assert manifest["overlength_excluded"] == [
        {
            "problem_id": "drop",
            "level": "Level 5",
            "sft_standard_token_length": 2049,
        }
    ]
    assert pd.read_parquet(output)["problem_id"].tolist() == ["keep"]
