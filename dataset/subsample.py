#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
import argparse
import json
import pathlib
import random
from typing import Any, Dict, List


def load_jsonl(path: pathlib.Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rec: Dict[str, Any] = json.loads(line)
                records.append(rec)
            except json.JSONDecodeError as e:
                print(f"[WARNING] Skipping invalid JSON at line {idx}: {e}")
                continue
    return records


def save_jsonl(data: List[Dict[str, Any]], path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in data:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def subsample(records: List[Dict[str, Any]], n: int, seed: int = 42) -> List[Dict[str, Any]]:
    total = len(records)
    if total <= n:
        chosen = records
    else:
        random.seed(seed)
        chosen = random.sample(records, n)

    # Sort by original id if present
    chosen.sort(key=lambda r: r.get("id", 1e18))
    return chosen


def main() -> None:
    ap = argparse.ArgumentParser(description="Subsample JSONL dataset with cap at 500 (keep original IDs).")
    ap.add_argument("--in", dest="inp", required=True, help="Input JSONL path")
    ap.add_argument("--out", dest="outp", required=True, help="Output JSONL path")
    ap.add_argument("--n", type=int, default=500, help="Cap sample size (default 500)")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    args = ap.parse_args()

    inp_path = pathlib.Path(args.inp)
    out_path = pathlib.Path(args.outp)

    records = load_jsonl(inp_path)
    if not records:
        print(f"[ERROR] No valid records found in {inp_path}")
        return

    sampled = subsample(records, args.n, seed=args.seed)

    save_jsonl(sampled, out_path)
    print(f"[Done] Wrote {len(sampled)} records to {out_path}")


if __name__ == "__main__":
    main()
