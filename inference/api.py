#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, json, time, argparse, pathlib, re
from typing import List, Dict, Any, Optional
from tqdm import tqdm   # <-- added

# ---------- Utils ----------
def count_words(text: str) -> int:
    return len(re.findall(r"\S+", text)) if text else 0

def extract_boxed_answer(text: str) -> Optional[str]:
    pattern = r"\\boxed\{([^}]*)\}"
    matches = re.findall(pattern, text)
    return matches[-1] if matches else None

def load_dataset(path: pathlib.Path) -> List[Dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in path.open("r", encoding="utf-8") if line.strip()]

# ---------- API clients ----------
def call_openai(model: str, messages: List[Dict[str, str]]) -> str:
    from openai import OpenAI
    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    resp = client.chat.completions.create(model=model, messages=messages, temperature=0.0)
    return resp.choices[0].message.content

def call_deepseek(model: str, messages: List[Dict[str, str]]) -> str:
    from openai import OpenAI
    client = OpenAI(api_key=os.environ.get("DEEPSEEK_API_KEY"),
                    base_url="https://api.deepseek.com")
    resp = client.chat.completions.create(model=model, messages=messages, temperature=0.0)
    return resp.choices[0].message.content

def call_anthropic(model: str, messages: List[Dict[str, str]]) -> str:
    import anthropic
    client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
    sys_prompt = "\n".join([m["content"] for m in messages if m["role"] == "system"])
    user_content = "\n".join([m["content"] for m in messages if m["role"] == "user"])
    resp = client.messages.create(
        model=model,
        system=sys_prompt or None,
        messages=[{"role": "user", "content": user_content}],
        max_tokens=1024,
        temperature=0.0,
    )
    return resp.content[0].text

# ---------- Main ----------
def main():
    ap = argparse.ArgumentParser(description="Run inference with API black-box models")
    ap.add_argument("--provider", choices=["openai", "deepseek", "anthropic"], required=True,
                    help="Which API provider to use")
    ap.add_argument("--model", type=str, required=True, help="Model name (e.g., gpt-4o, deepseek-chat, claude-3-opus)")
    ap.add_argument("--dataset", type=str, required=True, help="Input dataset JSONL/JSON")
    ap.add_argument("--save", type=str, required=True, help="Output JSONL file")
    ap.add_argument("--extract-boxed", action="store_true")
    ap.add_argument("--print-questions", action="store_true", help="Print each question as it runs")
    args = ap.parse_args()

    dataset_path = pathlib.Path(args.dataset)
    dataset = load_dataset(dataset_path)

    outp = pathlib.Path(args.save)
    outp.parent.mkdir(parents=True, exist_ok=True)

    n = 0
    with outp.open("w", encoding="utf-8") as fw, tqdm(total=len(dataset), desc="Inference", ncols=100) as pbar:
        for rec in dataset:
            qid   = rec.get("id")
            qtext = rec.get("question")
            gold  = rec.get("ground_truth")
            prompts_dict = rec.get("prompts", {})

            if args.print_questions:
                print(f"\n[Q#{qid}] {qtext}")

            outputs = {}
            for style, pobj in prompts_dict.items():
                msgs = pobj.get("messages", [])
                if not msgs: 
                    continue
                t0 = time.time()
                try:
                    if args.provider == "openai":
                        text = call_openai(args.model, msgs)
                    elif args.provider == "deepseek":
                        text = call_deepseek(args.model, msgs)
                    elif args.provider == "anthropic":
                        text = call_anthropic(args.model, msgs)
                    else:
                        raise ValueError("Unknown provider")
                except Exception as e:
                    text = f"[ERROR] {e}"
                t1 = time.time()

                entry = {
                    "full_response": text,
                    "length": {"chars": len(text), "words": count_words(text)},
                    "latency_s": round(t1 - t0, 3),
                }
                if args.extract_boxed:
                    entry["boxed_answer"] = extract_boxed_answer(text)
                outputs[style] = entry

            fw.write(json.dumps({
                "id": qid, "question": qtext, "ground_truth": gold, "outputs": outputs
            }, ensure_ascii=False) + "\n")
            n += 1
            pbar.update(1)

    print(f"[Done] Wrote {n} results to {outp}")


if __name__ == "__main__":
    main()
