#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from datasets import load_dataset
import pathlib, json

out_dir = pathlib.Path("./input_data")
out_dir.mkdir(parents=True, exist_ok=True)

print("[Loading] LiveCodeBench v6...")
from datasets import load_dataset
dataset = load_dataset("livecodebench/code_generation", split="test")


for split in dataset.keys():
    out_path = out_dir / f"livecodebench_v6_{split}.jsonl"
    count = 0
    with out_path.open("w", encoding="utf-8") as f:
        for i, ex in enumerate(dataset[split]):
            q = ex.get("prompt")
            a = ex.get("canonical_solution")
            if not q or not a:   # Skip broken or empty examples
                continue
            rec = {
                "id": count,  # reindex valid items
                "question": q,
                "answer": a,
                "meta": {
                    "problem_id": ex.get("problem_id"),
                    "language": ex.get("language"),
                    "test_cases": ex.get("test_cases", []),
                }
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
    print(f"[Saved] {split}: {count} valid items → {out_path}")

print("[Done] Filtered dataset saved in ./input_data/")
