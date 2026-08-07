"""MATH boxed-answer extraction and timeout-bounded equivalence grading."""

from __future__ import annotations

import signal
from typing import Any


class MathGradeTimeout(Exception):
    """Raised inside a grading subprocess when symbolic verification times out."""


def initialize_math_grader_worker() -> None:
    """Load symbolic-grading modules before a worker accepts timed grade tasks."""
    from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify

    # Bind imports locally so static checkers see that this initializer is intentional.
    _ = (ExprExtractionConfig, LatexExtractionConfig, parse, verify)


def extract_last_boxed_answer(text: str) -> str:
    """Return the content of the last ``\\boxed``/``\\fbox`` expression."""
    start = max(text.rfind(r"\boxed"), text.rfind(r"\fbox"))
    if start < 0:
        raise ValueError("no boxed answer")
    command_end = start + (len(r"\boxed") if text.startswith(r"\boxed", start) else len(r"\fbox"))
    tail = text[command_end:]
    if tail.startswith(" "):
        answer = tail.strip().split("$", maxsplit=1)[0].splitlines()[0].strip()
        if not answer:
            raise ValueError("boxed answer is empty")
        return answer
    brace_start = text.find("{", start)
    if brace_start < 0:
        raise ValueError("boxed answer has no opening brace")
    depth = 0
    for index in range(brace_start, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                answer = text[brace_start + 1 : index].strip()
                if not answer:
                    raise ValueError("boxed answer is empty")
                return answer
    raise ValueError("boxed answer has unbalanced braces")


def _raise_timeout(_signum: int, _frame: Any) -> None:
    raise MathGradeTimeout("math verification timed out")


def grade_math_output_worker(
    model_output: str, gold_answer: str, *, timeout_seconds: int = 15
) -> dict[str, Any]:
    """Grade one output; intended to run in a spawned CPU subprocess."""
    from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify

    previous_handler = signal.signal(signal.SIGALRM, _raise_timeout)
    signal.alarm(timeout_seconds)
    try:
        gold = parse(r"\boxed{" + gold_answer + "}", (LatexExtractionConfig(),))
        prediction = parse(
            model_output, (ExprExtractionConfig(), LatexExtractionConfig())
        )
        parsed = bool(prediction)
        correct = bool(
            gold
            and prediction
            and any(verify(gold_value, pred_value) for gold_value in gold for pred_value in prediction)
        )
        try:
            extracted = extract_last_boxed_answer(model_output)
        except ValueError:
            extracted = None
        return {
            "is_correct": correct,
            "parsed": parsed,
            "extracted_answer_text": extracted,
            "grade_status": "ok",
        }
    except MathGradeTimeout:
        return {
            "is_correct": False,
            "parsed": False,
            "extracted_answer_text": None,
            "grade_status": "timeout",
        }
    except Exception as error:
        return {
            "is_correct": False,
            "parsed": False,
            "extracted_answer_text": None,
            "grade_status": f"error:{type(error).__name__}",
        }
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous_handler)
