from src.audit_excess_nll_math import boxed_step_breakdown


def test_boxed_breakdown_separates_final_boxed_steps_and_selection():
    traces = {
        "p": {"step_lines": ["derive", r"answer \\boxed{2}"]},
    }
    signals = {
        "p": {
            "status": "ok",
            "n_steps": 2,
            "step_nll": [2.0, 1.0],
            "step_reference_nll": [1.0, 3.0],
            "step_excess_nll": [1.0, -2.0],
            "selected_step_indices_nll": [0],
            "selected_step_indices_excess": [0],
            "selected_step_indices_depth": [1],
        }
    }

    result = boxed_step_breakdown(traces, signals)

    assert result["final_step_contains_boxed_trace_count"] == 1
    assert result["groups"]["boxed"]["step_count"] == 1
    assert result["groups"]["boxed"]["mean_excess_nll"] == -2.0
    assert result["selected_boxed_step_fraction"] == {
        "nll": 0.0,
        "excess_nll": 0.0,
        "depth_sat": 1.0,
    }
