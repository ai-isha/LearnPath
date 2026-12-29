import numpy as np
import pytest

from src import bkt

P = bkt.DEFAULT_PARAMS


def test_predict_correct_formula():
    # P(correct) = P(L)(1-S) + (1-P(L))G = 0.2*0.9 + 0.8*0.2 = 0.34
    assert bkt.predict_correct(0.2, P) == pytest.approx(0.34)


def test_update_after_correct_matches_hand_calculation():
    # posterior = 0.18 / 0.34 = 0.5294; then + (1-0.5294)*0.15 = 0.6
    assert bkt.update_mastery(0.2, True, P) == pytest.approx(0.6, abs=1e-3)


def test_update_after_wrong_matches_hand_calculation():
    # posterior = 0.2*0.1 / (0.02 + 0.8*0.8) = 0.0303; + 0.9697*0.15 = 0.1758
    assert bkt.update_mastery(0.2, False, P) == pytest.approx(0.1758, abs=1e-3)


def test_correct_increases_and_wrong_decreases_high_mastery():
    assert bkt.update_mastery(0.5, True, P) > 0.5
    assert bkt.update_mastery(0.9, False, P) < 0.9


def test_mastery_stays_in_range():
    p = 0.2
    for answer in [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0]:
        p = bkt.update_mastery(p, bool(answer), P)
        assert 0.0 <= p <= 1.0


def test_mastery_threshold():
    assert bkt.MASTERY_THRESHOLD == 0.85
    assert bkt.is_mastered(0.85)
    assert not bkt.is_mastered(0.84)


def test_two_correct_answers_reach_mastery_with_defaults():
    p = bkt.update_mastery(0.2, True, P)
    p = bkt.update_mastery(p, True, P)
    assert bkt.is_mastered(p)


def test_trace_sequence_shapes_and_first_prediction():
    preds, masteries = bkt.trace_sequence([1, 0, 1], P)
    assert preds.shape == (3,) and masteries.shape == (3,)
    assert preds[0] == pytest.approx(bkt.predict_correct(P["p_init"], P))


def test_vectorised_log_likelihood_matches_loop_version():
    seqs = [[1, 0, 1, 1], [0, 0, 1, 1]]
    expected = 0.0
    for s in seqs:
        preds, _ = bkt.trace_sequence(s, P)
        expected += sum(np.log(p if a else 1 - p) for p, a in zip(preds, s))
    assert bkt.log_likelihood(seqs, P) == pytest.approx(expected)


def test_simulate_student_is_reproducible():
    a1, s1 = bkt.simulate_student(P, 10, np.random.default_rng(0))
    a2, s2 = bkt.simulate_student(P, 10, np.random.default_rng(0))
    assert a1 == a2 and s1 == s2 and len(a1) == 10
    # Once a simulated student knows the skill, they never forget.
    assert all(s1[i] <= s1[i + 1] for i in range(len(s1) - 1))


def test_fit_params_recovers_reasonable_values():
    true = {"p_init": 0.3, "p_learn": 0.2, "p_guess": 0.2, "p_slip": 0.1}
    rng = np.random.default_rng(1)
    seqs = [bkt.simulate_student(true, 12, rng)[0] for _ in range(300)]
    small_grid = {
        "p_init": np.arange(0.1, 0.6, 0.1),
        "p_learn": np.arange(0.1, 0.4, 0.1),
        "p_guess": np.arange(0.1, 0.4, 0.1),
        "p_slip": np.arange(0.05, 0.3, 0.05),
    }
    fitted, ll = bkt.fit_params(seqs, small_grid)
    for key in true:
        assert abs(fitted[key] - true[key]) <= 0.15, (key, fitted)
    # Fitted parameters must explain the data at least as well as the defaults.
    assert ll >= bkt.log_likelihood(seqs, P)
