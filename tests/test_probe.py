"""The setup probe's statistics and decisions (M2), on synthetic data."""

import numpy as np

from lir.probe import assess, choose_start_rule, linear_cka, outsized_states, participation_ratio


def test_participation_ratio_counts_directions():
    rng = np.random.default_rng(0)
    even = rng.standard_normal((5000, 8))
    assert abs(participation_ratio(even) - 8) < 0.4
    one_direction = even * np.array([100, 1, 1, 1, 1, 1, 1, 1])
    assert participation_ratio(one_direction) < 1.1


def test_one_outsized_state_collapses_the_ratio():
    """What the health check is for: a single state with a start-position norm."""
    rng = np.random.default_rng(0)
    states = rng.standard_normal((10000, 64))
    assert participation_ratio(states) > 50 and outsized_states(states) == 0
    states[1234] *= 200
    assert participation_ratio(states) < 2
    assert outsized_states(states) == 1


def test_linear_cka():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2000, 8))
    rotation, _ = np.linalg.qr(rng.standard_normal((8, 8)))
    assert abs(linear_cka(x, x) - 1) < 1e-9
    assert abs(linear_cka(x, 3.0 * x @ rotation + 5.0) - 1) < 1e-9  # blind to rotation, scale and offset
    assert linear_cka(x, rng.standard_normal((2000, 8))) < 0.05


def test_start_rule_keeps_the_default_without_a_start_token():
    choice = choose_start_rule({}, has_start_token=False)
    assert choice["rule"] == "newline"


def test_start_rule_needs_more_than_noise_to_leave_the_default():
    rng = np.random.default_rng(0)
    newline = 2.0 + 0.3 * rng.standard_normal(20)
    noise = 0.01 * rng.standard_normal(20)

    slightly_lower = {"newline": newline.tolist(), "tokenizer": (newline - 0.0008 + noise).tolist()}
    assert choose_start_rule(slightly_lower, True)["rule"] == "newline"

    clearly_lower = {"newline": newline.tolist(), "tokenizer": (newline - 0.05 + noise).tolist()}
    choice = choose_start_rule(clearly_lower, True)
    assert choice["rule"] == "tokenizer" and choice["gap"] < -2 * choice["gap_standard_error"]

    clearly_higher = {"newline": newline.tolist(), "tokenizer": (newline + 0.5 + noise).tolist()}
    assert choose_start_rule(clearly_higher, True)["rule"] == "newline"  # a start token that breaks the model


def healthy():
    return {
        "patch_identity": {r: {"self_patch_max_abs_diff": 0.0, "control_min_abs_diff": 20.0} for r in "AB"},
        "nonfinite_states": {"A": 0, "B": 0},
        "participation_ratio": {"A": 145.1, "B": 126.2},
        "outsized_states": {"A": 0, "B": 0},
        "pairing": {"A2B": {"paired_share": 0.9996}, "B2A": {"paired_share": 0.9997}},
        "cka_web": 0.66,
    }


def test_assess_passes_a_healthy_record():
    assert assess(healthy()) == ([], [])


def test_assess_warns_on_the_start_token_artifact():
    record = healthy()
    record["participation_ratio"]["A"], record["outsized_states"]["A"], record["cka_web"] = 1.4, 1, 0.013
    failures, warnings = assess(record)
    assert failures == [] and len(warnings) == 3


def test_assess_fails_the_acceptance_checks():
    record = healthy()
    record["patch_identity"]["B"]["self_patch_max_abs_diff"] = 0.02
    record["patch_identity"]["A"]["control_min_abs_diff"] = 0.0
    record["pairing"]["A2B"]["paired_share"] = 0.95
    record["nonfinite_states"]["B"] = 3
    failures, _ = assess(record)
    assert len(failures) == 4
