from datasets import load_dataset
import json

def save_jsonl(data, path):
    with open(path, "w", encoding="utf-8") as f:
        for ex in data:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"[Saved] {len(data)} → {path}")
he = load_dataset("openai_humaneval")["test"]
he_data = [
    {
        "id": i,
        "question": ex["prompt"], 
        "answer": ex["canonical_solution"], 
        "signature": ex["entry_point"]
    }
    for i, ex in enumerate(he)
]
save_jsonl(he_data, "input_data/humaneval.jsonl")

mbpp = load_dataset("mbpp")["test"]
mbpp_data = [
    {
        "id": i,
        "question": ex["text"],
        "answer": ex["code"],
        "tests": ex.get("test_list", [])
    }
    for i, ex in enumerate(mbpp)
]
save_jsonl(mbpp_data, "input_data/mbpp.jsonl")


