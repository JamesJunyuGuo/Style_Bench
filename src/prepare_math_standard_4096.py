#!/usr/bin/env python3
"""Materialize the Addendum-C all-trace MATH standard-SFT parquet."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from src.prepare_setting_scan_data import prepare_train


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()

    payload = {
        "schema_version": 1,
        "purpose": "Phase-A 1.5B/MATH 4096-token standard reference",
        **prepare_train(args.traces, args.output, max_length=4096),
    }
    if payload["train_count"] != 6434 or payload["overlength_excluded_count"] != 0:
        raise ValueError("Addendum-C standard data must retain all 6434 teacher traces")
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.manifest.with_suffix(args.manifest.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    os.replace(temporary, args.manifest)
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
