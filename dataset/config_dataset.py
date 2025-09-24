#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
import argparse, json, pathlib, os
from typing import List, Dict, Any, Optional

# =================== System prompts (MODIFIED to show full reasoning) ============

COT_SYS = (
    "You are a careful math solver. Think step by step and show all your work clearly.\n"
    "Explain your reasoning process, then provide your final answer.\n"
    "At the end, put your final numerical answer in \\boxed{<answer>} format."
)

TOT_SYS = (
    "Imagine three different experts are solving this math problem together.\n"
    "Each expert contributes their reasoning step by step. They discuss, check each other's work, and collaborate.\n"
    "Show this collaborative problem-solving process with clear reasoning.\n"
    "At the end, put the final agreed-upon answer in \\boxed{<answer>} format."
)

AOT_SYS = (
    "Use two-phase reasoning to solve this problem:\n"
    "Phase 1 - Forward Analysis: Think step by step through the problem from start to finish.\n"
    "Phase 2 - Verification: Work backward from your answer to double-check it's correct.\n"
    "Show both phases of your reasoning clearly.\n"
    "At the end, put your final answer in \\boxed{<answer>} format."
)

# =================== Tail constraint (MODIFIED to allow reasoning) =========

def build_tail_constraint() -> str:
    # Modified to allow reasoning before the final answer
    return (
        "Please solve this step by step, showing all your work and reasoning.\n"
        "Put your final numerical answer in \\boxed{<answer>} at the very end."
    )

def build_user_block(question_text: str,
                     style_hint: Optional[str],
                     context_snippets: Optional[str] = None) -> str:
    parts = []
    if context_snippets:
        parts.append(f"Context:\n{context_snippets}\n")
    parts.append(f"Problem:\n{question_text}\n")
    if style_hint:
        parts.append(style_hint)
    parts.append("\n" + build_tail_constraint())
    return "\n".join(parts).strip()

# =================== CoD: local YAML few-shots ================================

def normalize_cod_answer(ans: str) -> str:
    """Normalize CoD few-shot answers to end with \boxed{} and remove extra tags."""
    import re
    # remove <answer> tags if present
    ans = re.sub(r"<\/?answer>", "", ans).strip()
    # remove <|im_start|> etc if they appear
    ans = re.sub(r"<\|im_start\|>.*?<\|im_end\|>", "", ans, flags=re.DOTALL).strip()
    # replace legacy #### style endings with boxed
    ans = re.sub(r"####\s*([A-Za-z0-9\-\+\/]+)", r"\\boxed{\1}", ans)
    # replace "<answer> x </answer>" with \boxed{x}
    ans = re.sub(r"<\s*answer\s*>\s*(.*?)\s*<\s*/\s*answer\s*>", r"\\boxed{\1}", ans)
    # if already has boxed, leave as-is
    if "\\boxed{" not in ans:
        # fallback: box the last token/number
        m = re.findall(r"([0-9]+[A-Za-z0-9]*)", ans)
        if m:
            ans = ans + f"\n\n\\boxed{{{m[-1]}}}"
    return ans.strip()

def build_cod_messages(question_text: str,
                       *,
                       cod_paths: Optional[List[str]] = None,
                       config_root: str = "./config",
                       system_prefix: Optional[str] = None,
                       format_suffix: Optional[str] = None) -> List[Dict[str, str]]:
    """
    CoD uses local few-shot YAMLs with schema:
      config['fewshot'] = [{ 'question': ..., 'answer': ...}, ...]
    Normalized to always end in \boxed{}.
    """
    import yaml

    default_paths = [
        "/cod/date_cod.yaml",
        "/cod/gsm8k_cod.yaml", 
        "/cod/sports_cod.yaml",
        "/cod/coin_flip_cod.yaml",
    ]
    paths = cod_paths or default_paths

    sys_content = (
        (system_prefix or "Use a Draft→Refine workflow to solve problems step by step.") +
        " Show your draft solution, then refine and improve it with detailed reasoning. " +
        (format_suffix or "") +
        "\nAt the end, put your final answer in \\boxed{<answer>} format."
    )
    messages = [{'role': 'system', 'content': sys_content}]

    # Load one or more YAML files for few-shots
    for rel_path in paths:
        yaml_path = os.path.join(config_root, rel_path.lstrip("/"))
        if not os.path.isfile(yaml_path):
            print(f"[WARNING] CoD YAML not found: {yaml_path}, skipping")
            continue
        try:
            with open(yaml_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            fewshots = config.get('fewshot', [])
            for fs in fewshots:
                q = fs.get("question", "").strip()
                a = normalize_cod_answer(fs.get("answer", "").strip())
                if q and a:
                    messages.append({'role': 'user', 'content': q})
                    messages.append({'role': 'assistant', 'content': a})
        except Exception as e:
            print(f"[WARNING] Error loading {yaml_path}: {e}")
            continue

    # Add the actual input question at the end
    user = f"{question_text}\n\n{build_tail_constraint()}"
    messages.append({'role': 'user', 'content': user})
    return messages

# =================== SoT: external library ====================================

def build_sot_messages(question_text: str,
                       sot_kwargs: Optional[dict] = None) -> List[Dict[str, str]]:
    """
    Requires: pip install git+https://github.com/SimonAytes/SoT.git
    """
    try:
        from sketch_of_thought import SoT
        sot = SoT(**(sot_kwargs or {}))
        paradigm = sot.classify_question(question_text)
        messages = sot.get_initialized_context(
            paradigm,
            question_text,
            format="llm",
            include_system_prompt=True
        )
        # Modify the system message to allow reasoning
        for msg in messages:
            if msg["role"] == "system":
                msg["content"] = msg["content"].replace(
                    "output exactly one line and NOTHING else",
                    "show your step-by-step reasoning, then put your final answer in \\boxed{<answer>}"
                )
        # Append a final user reminder for reasoning + boxed format
        messages.append({
            "role": "user",
            "content": build_tail_constraint()
        })
        return messages
    except Exception as e:
        # Fallback if SoT library is not available
        print(f"[WARNING] SoT library not available: {e}")
        print("[INFO] Using fallback structured reasoning approach for SoT")
        return [
            {
                "role": "system",
                "content": (
                    "You are a reasoning expert who uses structured symbolic thinking. "
                    "Break down problems into variables, equations, and step-by-step calculations. "
                    "Show all your mathematical work clearly, then put your final answer in \\boxed{<answer>} format."
                )
            },
            {
                "role": "user", 
                "content": (
                    f"{question_text}\n\n"
                    "Solve this using structured reasoning:\n"
                    "1. Define variables for the given information\n"
                    "2. Set up equations that represent the relationships\n" 
                    "3. Solve step by step with clear calculations\n"
                    "4. Verify your answer makes sense\n\n"
                    f"{build_tail_constraint()}"
                )
            }
        ]

# =================== Generic styles (CoT / ToT / AoT) =========================

def build_generic_messages(question_text: str,
                           style: str,
                           *,
                           context_snippets: Optional[str] = None) -> List[Dict[str, str]]:
    sys_map = {
        "cot": COT_SYS,
        "tot": TOT_SYS, 
        "aot": AOT_SYS,
    }
    style_key = style.lower()
    if style_key not in sys_map:
        raise ValueError(f"Unsupported style '{style}'. Use CoT/ToT/AoT/CoD/SoT.")
    sys_content = sys_map[style_key].strip()

    if style_key == "cot":
        hint = "Let's work through this step by step, showing all calculations."
    elif style_key == "tot":
        hint = ("Show how the three experts would collaborate on this problem, "
                "with each contributing their reasoning and checking each other's work.")
    else:  # aot
        hint = ("Use both forward analysis and backward verification. "
                "Show both phases of your reasoning clearly.")

    user = build_user_block(question_text, hint, context_snippets)
    return [
        {"role": "system", "content": sys_content},
        {"role": "user", "content": user},
    ]

# =================== Facade to build one style =================================

def build_one_style(question_text: str,
                    style: str,
                    *,
                    context_snippets: Optional[str] = None,
                    # CoD
                    cod_paths: Optional[List[str]] = None,
                    config_root: str = "./config",
                    cod_system_prefix: Optional[str] = None,
                    format_suffix: Optional[str] = None,
                    # SoT
                    sot_kwargs: Optional[dict] = None) -> Dict[str, Any]:

    style_key = style.lower()
    if style_key == "cod":
        messages = build_cod_messages(
            question_text,
            cod_paths=cod_paths,
            config_root=config_root,
            system_prefix=cod_system_prefix,
            format_suffix=format_suffix,
        )
    elif style_key == "sot":
        messages = build_sot_messages(question_text, sot_kwargs=sot_kwargs)
    else:  # CoT / ToT / AoT
        messages = build_generic_messages(question_text, style_key,
                                          context_snippets=context_snippets)

    # Flat prompt for plain-LM fallback if needed
    sys_txt = next((m["content"] for m in messages if m["role"] == "system"), "").strip()
    user_txt = next((m["content"] for m in messages if m["role"] == "user"), "").strip()
    prompt_str = f"System:\n{sys_txt}\n\nUser:\n{user_txt}\n\nAssistant:" if sys_txt and user_txt else ""

    # Modified stop tokens - allow reasoning but still try to stop after boxed answer
    stop = ["\\boxed{", "\n\n---", "\n\nProblem:"]  # Less restrictive stopping
    meta = {
        "style": style_key,
        "boxed_regex": r"\\boxed\{[^}]*\}",
        "note": "Model will show full reasoning, then provide final answer in \\boxed{} format."
    }
    return {
        "messages": messages,
        "prompt_str": prompt_str,
        "stop": stop,
        "meta": meta
    }

# =================== I/O helpers ==============================================

POSSIBLE_Q_KEYS = ["question", "prompt", "Problem", "input", "text", "query", "instruction"]
POSSIBLE_A_KEYS = ["answer", "gold_answer", "label", "target", "output", "ground_truth"]

def load_items(path: str) -> List[Dict[str, Any]]:
    p = pathlib.Path(path)
    if not p.exists():
        raise FileNotFoundError(path)
    if p.suffix.lower() == ".jsonl":
        out = []
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip(): continue
                out.append(json.loads(line))
        return out
    # .json expected: list of objects
    obj = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(obj, list):
        return obj
    raise ValueError("JSON must be a list of objects.")

def extract_fields(item: Dict[str, Any],
                   q_key: Optional[str],
                   a_key: Optional[str]) -> Dict[str, Any]:
    # Question
    if q_key and q_key in item:
        q = item[q_key]
    else:
        q = None
        for k in POSSIBLE_Q_KEYS:
            if k in item:
                q = item[k]; break

    # Ground truth (optional)
    if a_key and a_key in item:
        a = item[a_key]
    else:
        a = None
        for k in POSSIBLE_A_KEYS:
            if k in item:
                a = item[k]; break

    # Optional code signature guess (kept for completeness; not used in boxed tail)
    sig = item.get("signature") or item.get("entry_point") or item.get("function_signature") or None
    return {"question": q, "ground_truth": a, "code_signature": sig}

# =================== Main =====================================================

def main():
    ap = argparse.ArgumentParser(description="Dataset-agnostic prompt pack builder with full reasoning (modified version).")
    ap.add_argument("--in", dest="inp", type=str, required=True, help="Input JSON/JSONL (list/lines of objects).")
    ap.add_argument("--out", dest="outp", type=str, required=True, help="Output JSONL file.")
    ap.add_argument("--styles", type=str, default="CoT,ToT,AoT,CoD,SoT",
                    help="Comma-separated: CoT,ToT,AoT,CoD,SoT")
    ap.add_argument("--question-key", type=str, default=None, help="Optional explicit question field name.")
    ap.add_argument("--answer-key", type=str, default=None, help="Optional explicit ground-truth field name.")
    ap.add_argument("--context", type=str, default=None, help="Optional context string for CoT/ToT/AoT.")
    # CoD controls
    ap.add_argument("--cod-config-root", type=str, default="./config")
    ap.add_argument("--cod-path", action="append", default=None,
                    help="Repeat to add YAML few-shot paths (e.g., /cod/gsm8k_cod.yaml)")
    ap.add_argument("--cod-system-prefix", type=str, default="Use a Draft→Refine workflow to solve problems step by step.")
    ap.add_argument("--format-suffix", type=str, default="")
    # SoT controls
    ap.add_argument("--sot-kwargs", type=str, default=None,
                    help='JSON string passed to SoT(**kwargs)')

    args = ap.parse_args()

    items = load_items(args.inp)
    styles = [s.strip() for s in args.styles.split(",") if s.strip()]
    sot_kwargs = json.loads(args.sot_kwargs) if args.sot_kwargs else None

    out_path = pathlib.Path(args.outp)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n = 0
    with out_path.open("w", encoding="utf-8") as f:
        for idx, item in enumerate(items):
            fields = extract_fields(item, args.question_key, args.answer_key)
            q = fields["question"]
            if q is None:
                continue  # skip if we can't find a question

            rec = {
                "id": idx,
                "question": q,
                "ground_truth": fields["ground_truth"],
                "meta": {
                    "source_item": item.get("id") or item.get("uuid") or None
                },
                "prompts": {}
            }

            for style in styles:
                try:
                    built = build_one_style(
                        question_text=q,
                        style=style,
                        context_snippets=args.context,
                        # CoD
                        cod_paths=args.cod_path,
                        config_root=args.cod_config_root,
                        cod_system_prefix=args.cod_system_prefix,
                        format_suffix=args.format_suffix,
                        # SoT
                        sot_kwargs=sot_kwargs,
                    )
                    rec["prompts"][style] = {
                        "messages": built["messages"],
                        "prompt_str": built["prompt_str"], 
                        "stop": built["stop"],
                        "meta": built["meta"],
                    }
                except Exception as e:
                    print(f"[WARNING] Error building style {style}: {e}")
                    rec["prompts"][style] = {"error": f"{type(e).__name__}: {e}"}

            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1

    print(f"[Done] Wrote {n} records to {args.outp}")
    print("[INFO] Prompts now request full step-by-step reasoning before final \\boxed{} answer")

if __name__ == "__main__":
    main()