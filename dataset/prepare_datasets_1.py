#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from datasets import load_dataset
import json

def save_jsonl(data, path):
    with open(path, "w", encoding="utf-8") as f:
        for ex in data:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"[Saved] {len(data)} → {path}")

# ================= GSM8K =================
gsm = load_dataset("gsm8k", "main")["test"]
gsm_data = [{"id": i, "question": ex["question"], "answer": ex["answer"]} 
            for i, ex in enumerate(gsm)]
save_jsonl(gsm_data, "input_data/gsm8k_test.jsonl")

# ================= LogiQA =================
logiqa = load_dataset("lucasmccabe/logiqa")["validation"]
logiqa_data = []
for i, ex in enumerate(logiqa):
    context = ex.get("context", "")
    query = ex["query"]
    options = ex["options"]
    full_q = f"{context}\nQuestion: {query}\nOptions:\n" + \
             "\n".join([f"{j}) {opt}" for j, opt in zip(['A','B','C','D'], options)])
    ans = ex["correct_option"]
    logiqa_data.append({"id": i, "question": full_q, "answer": ans})
save_jsonl(logiqa_data, "input_data/logiqa.jsonl")

# ================= CommonsenseQA =================
csqa = load_dataset("commonsense_qa")["validation"]
csqa_data = []
for i, ex in enumerate(csqa):
    q = ex["question"]
    labels = ex["choices"]["label"]
    texts = ex["choices"]["text"]
    formatted = [f"{lab}) {txt}" for lab, txt in zip(labels, texts)]
    full_q = f"{q}\nOptions:\n" + "\n".join(formatted)
    csqa_data.append({"id": i, "question": full_q, "answer": ex["answerKey"]})
save_jsonl(csqa_data, "input_data/commonsenseqa.jsonl")
