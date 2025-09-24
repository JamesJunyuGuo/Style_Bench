#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
import argparse, json, time, pathlib, re
from typing import List, Dict, Any, Optional
from vllm import LLM, SamplingParams

# --------- Gemma chat rendering ---------
def render_gemma(messages: List[Dict[str, str]]) -> str:
    """
    Render chat messages for Gemma family (Gemma-2B/7B, Gemma-2-9B, 27B, etc.)
    Template:
      <bos><start_of_turn>role
      ...content...
      <end_of_turn>
    """
    rendered = ""
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "").strip()
        if role == "system":
            rendered += f"<bos><start_of_turn>user\n{content}<end_of_turn>\n"
        elif role == "user":
            rendered += f"<start_of_turn>user\n{content}<end_of_turn>\n"
        elif role == "assistant":
            rendered += f"<start_of_turn>model\n{content}<end_of_turn>\n"
    # Ensure final assistant prefix
    if not rendered.endswith("\n"):
        rendered += "\n"
    rendered += "<start_of_turn>model\n"
    return rendered

def count_words(text: str) -> int:
    return len(re.findall(r"\S+", text)) if text else 0

def extract_boxed_answer(text: str) -> Optional[str]:
    pattern = r"\\boxed\{([^}]*)\}"
    matches = re.findall(pattern, text)
    return matches[-1] if matches else None

# --------- Dataset loading ---------
def load_dataset(path: pathlib.Path) -> List[Dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith("["):
        return json.loads(text)
    data = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                data.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"[WARN] Skipping line due to JSON error: {e}")
    return data

# --------- Main ---------
def main():
    ap = argparse.ArgumentParser(description="Run inference with Gemma family models")
    ap.add_argument("--model", type=str, required=True,
                    help="HF model id/path (e.g., google/gemma-2-9b-it)")
    ap.add_argument("--dataset", type=str, required=True,
                    help="Input JSONL/JSON dataset")
    ap.add_argument("--save", type=str, required=True,
                    help="Output JSONL file")
    ap.add_argument("--tp", type=int, default=None, help="tensor_parallel_size")
    ap.add_argument("--gpu-mem-util", type=float, default=0.90)
    ap.add_argument("--dtype", type=str, default=None)
    ap.add_argument("--max-model-len", type=int, default=4096)
    # sampling
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=-1)
    ap.add_argument("--repetition-penalty", type=float, default=1.0)
    # logging
    ap.add_argument("--extract-boxed", action="store_true")
    ap.add_argument("--save-prompts", action="store_true")
    ap.add_argument("--debug-prompts", action="store_true")

    args = ap.parse_args()

    # Init model
    init_kwargs: Dict[str, Any] = {
        "model": args.model,
        "gpu_memory_utilization": args.gpu_mem_util,
        "trust_remote_code": True,
        "max_model_len": args.max_model_len,
    }
    if args.tp: init_kwargs["tensor_parallel_size"] = args.tp
    if args.dtype: init_kwargs["dtype"] = args.dtype

    print(f"[Init] {init_kwargs}")
    t0 = time.time()
    llm = LLM(**init_kwargs)
    tok = llm.get_tokenizer()
    t1 = time.time()
    print(f"[Init] Ready in {t1 - t0:.2f}s")

    # Stop tokens to avoid rambling
    stop_tokens = ["<end_of_turn>", "<start_of_turn>user"]

    sp_kwargs = {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
        "repetition_penalty": args.repetition_penalty,
        "stop": stop_tokens,
    }
    if args.top_k > 0:
        sp_kwargs["top_k"] = args.top_k
    sp = SamplingParams(**sp_kwargs)

    dataset_path = pathlib.Path(args.dataset)
    dataset = load_dataset(dataset_path)

    outp = pathlib.Path(args.save)
    outp.parent.mkdir(parents=True, exist_ok=True)

    n = 0
    with outp.open("w", encoding="utf-8") as fw:
        for rec in dataset:
            qid   = rec.get("id")
            qtext = rec.get("question")
            gold  = rec.get("ground_truth")
            prompts_dict = rec.get("prompts", {})

            styles, rendered_prompts = [], []
            for style, pobj in prompts_dict.items():
                msgs = pobj.get("messages")
                if not msgs: continue
                ptxt = render_gemma(msgs)
                styles.append(style)
                rendered_prompts.append(ptxt)
                if args.debug_prompts:
                    print(f"\n[DEBUG] Prompt for {style}:\n{ptxt}")

            if not styles:
                fw.write(json.dumps({"id": qid, "question": qtext, "ground_truth": gold, "outputs": {}}) + "\n")
                continue

            outs = llm.generate(rendered_prompts, sp)

            outputs: Dict[str, Any] = {}
            for i, ro in enumerate(outs):
                style = styles[i]
                if ro.outputs:
                    best = ro.outputs[0]
                    full_response = best.text or ""
                    finish_reason = getattr(best, "finish_reason", None)
                else:
                    full_response, finish_reason = "", None

                entry = {
                    "full_response": full_response,
                    "length": {"chars": len(full_response), "words": count_words(full_response)},
                    "finish_reason": finish_reason,
                }
                if args.extract_boxed:
                    entry["boxed_answer"] = extract_boxed_answer(full_response)
                if args.save_prompts:
                    entry["rendered_prompt"] = rendered_prompts[i]

                outputs[style] = entry

            result = {"id": qid, "question": qtext, "ground_truth": gold, "outputs": outputs}
            fw.write(json.dumps(result, ensure_ascii=False) + "\n")
            n += 1

    print(f"[Done] Wrote {n} results to {outp}")


if __name__ == "__main__":
    main()
