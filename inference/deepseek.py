#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
import argparse, json, time, pathlib, re
from typing import List, Dict, Any, Optional
from vllm import LLM, SamplingParams

# --------- Chat rendering (DeepSeek family) ---------
def render_with_template(tok, messages: List[Dict[str, str]]) -> Optional[str]:
    """
    Prefer model's built-in chat template if available.
    DeepSeek R1 Distill models (e.g., -Qwen, -Llama) usually ship a template.
    """
    try:
        if hasattr(tok, "apply_chat_template"):
            return tok.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,  # end with assistant turn
            )
    except Exception:
        return None
    return None

def render_qwen_style(messages: List[Dict[str, str]]) -> str:
    """
    Qwen-like fallback used by many DeepSeek R1 Distill checkpoints.
    <|im_start|>user ... <|im_end|>
    <|im_start|>assistant
    """
    return "".join(
        f"<|im_start|>{m.get('role','user')}\n{m.get('content','')}<|im_end|>\n"
        for m in messages
    ) + "<|im_start|>assistant\n"

def render_generic_dialog(messages: List[Dict[str, str]]) -> str:
    """
    Very safe, plain fallback if nothing else works.
    Ends with 'Assistant:' to cue generation.
    """
    parts = []
    for m in messages:
        role = (m.get("role") or "user").lower()
        content = m.get("content","")
        if role == "system":
            parts.append(f"System:\n{content}\n\n")
        elif role == "assistant":
            parts.append(f"Assistant:\n{content}\n\n")
        else:
            parts.append(f"User:\n{content}\n\n")
    parts.append("Assistant:\n")
    return "".join(parts)

def normalize_messages(messages: List[Dict[str, str]]) -> List[Dict[str,str]]:
    norm = []
    for m in messages:
        role = (m.get("role") or "user").lower()
        if role not in ("system", "user", "assistant"):
            role = "user"
        norm.append({"role": role, "content": m.get("content","")})
    return norm

def render_deepseek(tok, messages: List[Dict[str, str]]) -> str:
    msgs = normalize_messages(messages)
    templ = render_with_template(tok, msgs)
    if templ is not None:
        return templ
    # Try Qwen-style fallback first (works for many DeepSeek R1 Distill variants)
    try:
        return render_qwen_style(msgs)
    except Exception:
        pass
    # Final plain-text fallback
    return render_generic_dialog(msgs)

# --------- Utilities ---------
def count_words(text: str) -> int:
    return len(re.findall(r"\S+", text)) if text else 0

def extract_boxed_answer(text: str) -> Optional[str]:
    """Extract answer from \boxed{} if present, otherwise return None"""
    pattern = r"\\boxed\{([^}]*)\}"
    matches = re.findall(pattern, text)
    return matches[-1] if matches else None

def load_dataset(dataset_path: pathlib.Path):
    with dataset_path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

# --------- Main ---------
def main():
    ap = argparse.ArgumentParser(description="Run inference with DeepSeek family models")
    ap.add_argument("--model", type=str, required=True,
                    help="HF model id/path (e.g., deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B)")
    ap.add_argument("--dataset", type=str, required=True,
                    help="Input JSONL or JSON array dataset")
    ap.add_argument("--save", type=str, required=True,
                    help="Output JSONL with results")
    # vLLM engine
    ap.add_argument("--tp", type=int, default=None, help="tensor_parallel_size")
    ap.add_argument("--gpu-mem-util", type=float, default=0.90)
    ap.add_argument("--dtype", type=str, default=None)
    ap.add_argument("--max-model-len", type=int, default=None)
    # sampling
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=-1)
    ap.add_argument("--repetition-penalty", type=float, default=1.0)
    # logging
    ap.add_argument("--save-prompts", action="store_true")
    ap.add_argument("--save-token-ids", action="store_true")
    ap.add_argument("--extract-boxed", action="store_true")
    ap.add_argument("--debug-prompts", action="store_true")

    args = ap.parse_args()

    # Init vLLM
    init_kwargs: Dict[str, Any] = {
        "model": args.model,
        "gpu_memory_utilization": args.gpu_mem_util,
        "trust_remote_code": True,
    }
    if args.tp is not None: init_kwargs["tensor_parallel_size"] = args.tp
    if args.dtype: init_kwargs["dtype"] = args.dtype
    if args.max_model_len: init_kwargs["max_model_len"] = args.max_model_len

    print(f"[Init] {init_kwargs}")
    t0 = time.time()
    llm = LLM(**init_kwargs)
    tok = llm.get_tokenizer()
    t1 = time.time()
    print(f"[Init] Ready in {t1 - t0:.2f}s")

    # Stop sequences: EOS, Qwen-style <|im_end|>, and role starts
    stop_tokens = []
    for cand in [getattr(tok, "eos_token", None), "<|im_end|>"]:
        if cand and cand not in stop_tokens:
            stop_tokens.append(cand)
    for cand in [
        "<|im_start|>user", "<|im_start|>system", "<|im_start|>assistant",
        "User:", "System:", "Assistant:"
    ]:
        if cand not in stop_tokens:
            stop_tokens.append(cand)

    # Sampling params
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

    # Load data
    dataset_path = pathlib.Path(args.dataset)
    dataset = load_dataset(dataset_path)

    outp = pathlib.Path(args.save)
    outp.parent.mkdir(parents=True, exist_ok=True)

    n = 0
    with outp.open("a", encoding="utf-8") as fw:
        for rec in dataset:
            qid   = rec.get("id")
            qtext = rec.get("question")
            gold  = rec.get("ground_truth")
            prompts_dict = rec.get("prompts", {})

            styles: List[str] = []
            rendered_prompts: List[str] = []
            prompt_token_counts: List[Optional[int]] = []

            for style, pobj in prompts_dict.items():
                msgs = pobj.get("messages")
                if not msgs:
                    continue

                ptxt = render_deepseek(tok, msgs)
                styles.append(style)
                rendered_prompts.append(ptxt)

                if args.debug_prompts:
                    print(f"\n[DEBUG] Prompt for style '{style}':\n{ptxt}\n{'-'*60}")

                try:
                    prompt_len_tokens = len(tok(ptxt, add_special_tokens=False)["input_ids"])
                except Exception:
                    prompt_len_tokens = None
                prompt_token_counts.append(prompt_len_tokens)

            if not styles:
                fw.write(json.dumps({"id": qid, "question": qtext, "ground_truth": gold, "outputs": {}}) + "\n")
                continue

            # Generate
            t2 = time.time()
            outs = llm.generate(rendered_prompts, sp)
            t3 = time.time()

            outputs: Dict[str, Any] = {}
            for i, ro in enumerate(outs):
                style = styles[i]
                if ro.outputs:
                    best = ro.outputs[0]
                    full_response = best.text or ""
                    finish_reason = getattr(best, "finish_reason", None)
                    token_ids = getattr(best, "token_ids", None)
                    gen_tokens = len(token_ids) if token_ids is not None else None
                else:
                    full_response, finish_reason, token_ids, gen_tokens = "", None, None, None

                entry = {
                    "full_response": full_response,
                    "length": {
                        "chars": len(full_response),
                        "words": count_words(full_response),
                        "tokens_generated": gen_tokens,
                        "tokens_prompt": prompt_token_counts[i],
                    },
                    "finish_reason": finish_reason,
                    "latency_s": round((t3 - t2) / max(1, len(outs)), 4),
                }
                if args.extract_boxed:
                    entry["boxed_answer"] = extract_boxed_answer(full_response)
                if args.save_prompts:
                    entry["rendered_prompt"] = rendered_prompts[i]
                if args.save_token_ids:
                    entry["token_ids"] = token_ids

                outputs[style] = entry

            result = {
                "id": qid,
                "question": qtext,
                "ground_truth": gold,
                "outputs": outputs,
                "meta": {
                    "model": args.model,
                    "init_latency_s": round(t1 - t0, 4),
                    "batch_gen_latency_s": round(t3 - t2, 4),
                    "sampling": sp_kwargs,
                }
            }

            print("="*80)
            print(f"[Q#{qid}] {qtext}")
            for s in styles:
                summ = outputs[s]
                boxed_info = f", boxed={summ.get('boxed_answer', 'N/A')}" if args.extract_boxed else ""
                print(f"--- {s}: {summ['length']['tokens_generated']} toks,"
                      f" {summ['length']['words']} words,"
                      f" finish={summ['finish_reason']}," 
                      f" t={summ['latency_s']}s{boxed_info}")
                preview = (summ['full_response'] or "")[:200].replace("\n", "\\n")
                print(f"    Response: {preview}")

            fw.write(json.dumps(result, ensure_ascii=False) + "\n")
            n += 1

    print(f"[Done] Wrote {n} results to {outp}")

if __name__ == "__main__":
    main()
