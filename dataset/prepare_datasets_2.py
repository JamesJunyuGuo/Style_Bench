#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from datasets import load_dataset
import json

def save_jsonl(data, path):
    with open(path, "w", encoding="utf-8") as f:
        for ex in data:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"[Saved] {len(data)} → {path}")

# ================= AIME =================
aime = load_dataset("gneubig/aime-1983-2024")["train"]
aime_data = [
    {
        "id": i,
        "question": ex["Question"],
        "answer": ex["Answer"],
        "year": ex["Year"],
        "number": ex["Problem Number"]
    }
    for i, ex in enumerate(aime)
]
save_jsonl(aime_data, "input_data/aime_all.jsonl")
