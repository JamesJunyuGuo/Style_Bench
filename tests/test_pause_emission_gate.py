from src.check_pause_emission_gate import diagnostic_gate_passes, formal_gate_passes


def test_formal_gate_passes_only_when_all_emission_conditions_hold():
    reliable = {
        "sample_emission_rate": 0.95,
        "mean_to_training_k_ratio": 0.75,
        "cap_activated_samples": 0,
        "reliable_emission": True,
    }

    assert formal_gate_passes(reliable)
    assert not formal_gate_passes({**reliable, "sample_emission_rate": 0.949})
    assert not formal_gate_passes({**reliable, "mean_to_training_k_ratio": 1.251})
    assert not formal_gate_passes({**reliable, "cap_activated_samples": 1})
    assert not formal_gate_passes({**reliable, "reliable_emission": False})


def test_diagnostic_gate_requires_material_recovery_not_formal_reliability():
    recovered = {
        "sample_count": 64,
        "sample_emission_rate": 5 / 64,
        "mean_to_training_k_ratio": 0.2,
        "cap_activated_samples": 0,
        "reliable_emission": False,
    }

    assert diagnostic_gate_passes(recovered)
    assert not diagnostic_gate_passes({**recovered, "sample_emission_rate": 4 / 64})
    assert not diagnostic_gate_passes({**recovered, "cap_activated_samples": 1})
