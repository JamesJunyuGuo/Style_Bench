#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
import argparse, json, pathlib, os, csv, re
from typing import List, Dict, Any, Optional

# =================== Game of 24 rules ===================
GAME24_RULES = (
    "## Game of 24 — Basic Rules\n"
    "- You are given 4 numbers (order doesn’t matter).\n"
    "- Use each number exactly once.\n"
    "- Allowed operations: +  −  ×  ÷ and parentheses.\n"
    "- Form any valid arithmetic expression using these operations.\n"
    "- The goal is to make an expression that evaluates to 24.\n"
    "- If no solution exists, clearly answer \\boxed{No solution}.\n"
)

# =================== System prompts (with rules) ============
COT_SYS = (
    GAME24_RULES
    + "You are a careful solver. Think step by step and show all your work clearly.\n"
      "Explain your reasoning process, then provide your final expression (or 'No solution').\n"
      "At the end, put your final expression in \\boxed{[expression]} (or \\boxed{No solution})."
)

TOT_SYS = (
    GAME24_RULES
    + "Imagine three different experts are solving this puzzle together.\n"
      "Each expert contributes their reasoning step by step. They discuss, check each other's work, and collaborate.\n"
      "Show this collaborative process with clear reasoning.\n"
      "At the end, put the final agreed-upon expression in \\boxed{[expression]} (or \\boxed{No solution})."
)

AOT_SYS = (
    GAME24_RULES
    + "Use two-phase reasoning to solve this puzzle:\n"
      "Phase 1 - Forward Analysis: Propose a candidate expression.\n"
      "Phase 2 - Verification: Check it equals 24 and uses each number exactly once.\n"
      "Show both phases clearly.\n"
      "At the end, put the verified expression in \\boxed{[expression]} (or \\boxed{No solution})."
)

# =================== Tail constraint (expression-focused) =========
def build_tail_constraint() -> str:
    return (
        "Please solve this step by step, showing all your work and reasoning.\n"
        "Construct one valid arithmetic expression using the four numbers exactly once with +, −, ×, ÷ and parentheses that equals 24.\n"
        "If impossible, answer \\boxed{No solution}.\n"
        "Put your final result in \\boxed{[expression]} (or \\boxed{No solution}) at the very end."
    )

def build_user_block(puzzle_text: str,
                     style_hint: Optional[str],
                     context_snippets: Optional[str] = None) -> str:
    parts = []
    if context_snippets:
        parts.append(f"Context:\n{context_snippets}\n")
    parts.append(f"Puzzle: {puzzle_text}\n")
    if style_hint:
        parts.append(style_hint)
    parts.append("\n" + build_tail_constraint())
    return "\n".join(parts).strip()

# =================== CoD: local YAML few-shots ================================
def normalize_cod_answer(ans: str) -> str:
    ans = re.sub(r"</?answer>", "", ans).strip()
    ans = re.sub(r"<\|im_start\|>.*?<\|im_end\|>", "", ans, flags=re.DOTALL).strip()
    ans = re.sub(r"####\s*(.+)$", r"\\boxed{\1}", ans, flags=re.MULTILINE)
    if "\\boxed{" not in ans:
        m = re.findall(r"([0-9A-Za-z\+\-\*/\(\) :]+)$", ans)
        if m:
            ans = ans + f"\n\n\\boxed{{{m[-1].strip()}}}"
    return ans.strip()

def build_cod_messages(puzzle_text: str,
                       *,
                       cod_paths: Optional[List[str]] = None,
                       config_root: str = "./config",
                       system_prefix: Optional[str] = None,
                       format_suffix: Optional[str] = None) -> List[Dict[str, str]]:
    import yaml
    default_paths = []  # add game24-specific few-shots later if desired
    paths = cod_paths or default_paths

    sys_content = (
        (system_prefix or "Use a Draft→Refine workflow to solve puzzles step by step.") + " "
        + "Draft: propose a candidate expression. Refine: fix any issues (order of ops, number reuse, division by zero, wrong result). "
        + (format_suffix or "") + "\n"
        + GAME24_RULES
        + "At the end, put your final expression in \\boxed{[expression]} (or \\boxed{No solution})."
    )
    messages = [{'role': 'system', 'content': sys_content}]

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
                q = (fs.get("question") or "").strip()
                a = normalize_cod_answer((fs.get("answer") or "").strip())
                if q and a:
                    messages.append({'role': 'user', 'content': q})
                    messages.append({'role': 'assistant', 'content': a})
        except Exception as e:
            print(f"[WARNING] Error loading {yaml_path}: {e}")
            continue

    user = f"Puzzle: {puzzle_text}\n\n{build_tail_constraint()}"
    messages.append({'role': 'user', 'content': user})
    return messages

# =================== SoT: USE sketch_of_thought (with rules injected) =========
def build_sot_messages(puzzle_text: str,
                       sot_kwargs: Optional[dict] = None) -> List[Dict[str, str]]:
    """
    Uses the real sketch_of_thought SoT flow, then injects Game24 rules into the system prompt
    and relaxes the output restriction (allow step-by-step reasoning + boxed final expression).
    """
    try:
        from sketch_of_thought import SoT
        sot = SoT(**(sot_kwargs or {}))
        paradigm = sot.classify_question(puzzle_text)
        messages = sot.get_initialized_context(
            paradigm,
            puzzle_text,
            format="llm",
            include_system_prompt=True
        )
        # Inject rules & relax any strict "one line only" phrasing
        for msg in messages:
            if msg.get("role") == "system":
                content = msg.get("content", "")
                content = content.replace(
                    "output exactly one line and NOTHING else",
                    "show your step-by-step reasoning, then put your final expression in \\boxed{[expression]} (or \\boxed{No solution})"
                )
                msg["content"] = GAME24_RULES + content

        # Append a final reminder with tail constraint to ensure boxed formatting
        messages.append({
            "role": "user",
            "content": build_tail_constraint()
        })
        return messages
    except Exception as e:
        # Fallback (should rarely trigger if SoT is installed)
        print(f"[WARNING] SoT not available: {e}")
        return [
            {
                "role": "system",
                "content": (
                    GAME24_RULES
                    + "You are a reasoning expert using chunked symbolism: define numbers, try operator combinations, "
                      "track intermediate values, and verify equality to 24. Minimal words, but clear lines.\n"
                      "Finish with \\boxed{[expression]} or \\boxed{No solution}."
                )
            },
            {
                "role": "user",
                "content": (
                    f"Puzzle: {puzzle_text}\n\n"
                    "Solve using minimal, line-by-line symbolic steps:\n"
                    "1) Name the four numbers\n"
                    "2) Try candidate operations and parentheses, compute intermediate results\n"
                    "3) If you reach 24 with each number used exactly once, stop and present the expression\n"
                    "4) Else conclude No solution\n\n"
                    f"{build_tail_constraint()}"
                )
            }
        ]

# =================== Generic styles (CoT / ToT / AoT) =========================
def build_generic_messages(puzzle_text: str,
                           style: str,
                           *,
                           context_snippets: Optional[str] = None) -> List[Dict[str, str]]:
    sys_map = {"cot": COT_SYS, "tot": TOT_SYS, "aot": AOT_SYS}
    style_key = style.lower()
    if style_key not in sys_map:
        raise ValueError(f"Unsupported style '{style}'. Use CoT/ToT/AoT/CoD/SoT.")
    sys_content = sys_map[style_key].strip()

    if style_key == "cot":
        hint = "Let's work this out step by step, showing all calculations and parentheses explicitly."
    elif style_key == "tot":
        hint = "Have three experts propose, critique, and refine candidate expressions until they agree."
    else:
        hint = "Do forward analysis to propose an expression, then verify it equals 24 and uses each number once."

    user = build_user_block(puzzle_text, hint, context_snippets)
    return [
        {"role": "system", "content": sys_content},
        {"role": "user", "content": user},
    ]

# =================== Facade to build one style =================================
def build_one_style(puzzle_text: str,
                    style: str,
                    *,
                    context_snippets: Optional[str] = None,
                    cod_paths: Optional[List[str]] = None,
                    config_root: str = "./config",
                    cod_system_prefix: Optional[str] = None,
                    format_suffix: Optional[str] = None,
                    sot_kwargs: Optional[dict] = None) -> Dict[str, Any]:

    style_key = style.lower()
    if style_key == "cod":
        messages = build_cod_messages(
            puzzle_text,
            cod_paths=cod_paths,
            config_root=config_root,
            system_prefix=cod_system_prefix,
            format_suffix=format_suffix,
        )
    elif style_key == "sot":
        messages = build_sot_messages(puzzle_text, sot_kwargs=sot_kwargs)
    else:
        messages = build_generic_messages(puzzle_text, style_key, context_snippets=context_snippets)

    sys_txt = next((m["content"] for m in messages if m["role"] == "system"), "").strip()
    user_txt = next((m["content"] for m in messages if m["role"] == "user"), "").strip()
    prompt_str = f"System:\n{sys_txt}\n\nUser:\n{user_txt}\n\nAssistant:" if sys_txt and user_txt else ""

    stop = ["\\boxed{", "\n\n---", "\n\nProblem:"]
    meta = {
        "style": style_key,
        "boxed_regex": r"\\boxed\{[^}]*\}",
        "note": "For Game24: produce a final expression that equals 24, or \\boxed{No solution}."
    }
    return {
        "messages": messages,
        "prompt_str": prompt_str,
        "stop": stop,
        "meta": meta
    }

# =================== CSV loader ===============================================
def load_game24_csv(path: str) -> List[Dict[str, Any]]:
    p = pathlib.Path(path)
    if not p.exists():
        raise FileNotFoundError(path)
    rows = []
    with p.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows

# =================== Main =====================================================
def main():
    ap = argparse.ArgumentParser(description="Build Game24 prompt pack (CoT/ToT/AoT/CoD/SoT) with rules in system prompts.")
    ap.add_argument("--in", dest="inp", type=str, required=True, help="Input CSV (must have 'Puzzles' column).")
    ap.add_argument("--out", dest="outp", type=str, required=True, help="Output JSONL file.")
    ap.add_argument("--styles", type=str, default="CoT,ToT,AoT,CoD,SoT",
                    help="Comma-separated: CoT,ToT,AoT,CoD,SoT")
    ap.add_argument("--context", type=str, default=None, help="Optional extra context string.")
    ap.add_argument("--cod-config-root", type=str, default="./config")
    ap.add_argument("--cod-path", action="append", default=None,
                    help="Repeat to add YAML few-shot paths")
    ap.add_argument("--cod-system-prefix", type=str, default="Use a Draft→Refine workflow to solve puzzles step by step.")
    ap.add_argument("--format-suffix", type=str, default="")
    ap.add_argument("--sot-kwargs", type=str, default=None,
                    help='JSON string passed to SoT(**kwargs).')
    args = ap.parse_args()

    rows = load_game24_csv(args.inp)
    styles = [s.strip() for s in args.styles.split(",") if s.strip()]
    sot_kwargs = json.loads(args.sot_kwargs) if args.sot_kwargs else None

    out_path = pathlib.Path(args.outp)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n = 0
    with out_path.open("w", encoding="utf-8") as f:
        for idx, row in enumerate(rows):
            puzzle_raw = (row.get("Puzzles") or "").strip()
            if not puzzle_raw:
                continue
            # Normalize puzzle display e.g. "1 1 4 6" -> "1, 1, 4, 6"
            puzzle = ", ".join(puzzle_raw.split())

            meta = {
                "rank": row.get("Rank"),
                "amt_seconds": row.get("AMT (s)"),
                "solved_rate": row.get("Solved rate"),
                "sigma_mean_s": row.get("1-sigma Mean (s)"),
                "sigma_std_s": row.get("1-sigma STD (s)"),
            }

            rec = {
                "id": idx,
                "question": puzzle,          # keep 'question' for your downstream tooling
                "ground_truth": None,        # unknown expression
                "meta": meta,
                "prompts": {}
            }

            for style in styles:
                try:
                    built = build_one_style(
                        puzzle_text=puzzle,
                        style=style,
                        context_snippets=args.context,
                        cod_paths=args.cod_path,
                        config_root=args.cod_config_root,
                        cod_system_prefix=args.cod_system_prefix,
                        format_suffix=args.format_suffix,
                        sot_kwargs=sot_kwargs,
                    )
                    rec["prompts"][style] = {
                        "messages": built["messages"],
                        "prompt_str": built["prompt_str"],
                        "stop": built["stop"],
                        "meta": built["meta"],
                    }
                except Exception as e:
                    print(f"[WARNING] Error building style {style} for puzzle '{puzzle}': {e}")
                    rec["prompts"][style] = {"error": f"{type(e).__name__}: {e}"}

            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1

    print(f"[Done] Wrote {n} Game24 records to {args.outp}")
    print("[INFO] System prompts include Game24 rules; final answer must be an expression in \\boxed{...} (or \\boxed{No solution}).")

if __name__ == "__main__":
    main()
