"""Tests for abstention-aware evaluation and subject-level statistics."""

from __future__ import annotations

import numpy as np
import pytest

from hearguard import evaluation as ev
from hearguard import stats


def test_binary_decisions_ties_silence_and_nan():
    scores = np.array([
        [0.6, 0.4],       # -> 0
        [0.2, 0.9],       # -> 1
        [0.5, 0.5],       # tie -> abstain
        [0.5 + 1e-7, 0.5],  # within tol -> abstain
        [np.nan, 0.1],    # non-finite -> abstain
        [0.8, 0.1],       # silent flag -> abstain
    ])
    silent = np.array([False, False, False, False, False, True])
    dec = ev.binary_decisions(scores, silent=silent)
    assert dec.tolist() == [0, 1, -1, -1, -1, -1]


def test_accuracy_summary_abstentions_not_correct():
    y = np.array([0, 1, 0, 1])
    pred = np.array([0, 0, -1, 1])
    s = ev.accuracy_summary(y, pred)
    assert s["coverage"] == pytest.approx(0.75)
    assert s["selective_accuracy"] == pytest.approx(2 / 3)
    assert s["conservative_accuracy"] == pytest.approx(0.5)
    assert s["abstention_rate"] == pytest.approx(0.25)


def test_attack_summary_uses_clean_correct_windows_only():
    y = np.array([0, 1, 0, 1, 0])
    clean = np.array([0, 1, 0, 1, 1])   # last window wrong -> excluded
    attack = np.array([1, 1, 0, -1, 0])
    random = np.array([0, 0, 0, 1, 1])
    s = ev.attack_summary(y, clean, attack, random)
    assert s.n_clean_correct == 4
    # among first 4: attack wrong on window 0 only -> 0.25; window 3 abstains
    assert s.asr == pytest.approx(1 / 4)
    # random wrong on window 1 only -> 0.25
    assert s.random_wrong_rate == pytest.approx(1 / 4)
    assert s.excess_wrong_rate == pytest.approx(0.0)
    # decision changes: 0->1, 3->-1 => 2/4
    assert s.decision_change_rate == pytest.approx(0.5)


def test_defense_summary_abstention_is_not_attack_success():
    y = np.array([0, 1, 0, 1, 0, 1])
    clean = y.copy()
    attacked = np.array([1, 0, 0, 1, 1, 1])  # wrong on 0,1,4 -> ASR 3/6
    flagged_clean = np.zeros(6, dtype=bool)
    flagged_attacked = np.array([True, True, False, False, True, False])
    d = ev.defense_summary(y, clean, attacked, flagged_clean, flagged_attacked)
    assert d.attacked_asr == pytest.approx(0.5)
    assert d.guarded_asr == pytest.approx(0.0)
    assert d.relative_asr_reduction == pytest.approx(1.0)
    assert d.clean_abstention_rate == 0.0
    # now suppose 1 of 6 clean windows is flagged: conservative clean acc = 5/6
    fc = np.array([True, False, False, False, False, False])
    d2 = ev.defense_summary(y, clean, attacked, fc, flagged_attacked)
    assert d2.clean_accuracy_defended == pytest.approx(5 / 6)
    assert d2.clean_selective_accuracy == pytest.approx(1.0)
    # if attacked abstained on a window that clean got right, that is not wrong-speaker
    attacked2 = np.array([-1, 1, 0, 1, 0, 1])
    d3 = ev.defense_summary(y, clean, attacked2, flagged_clean, flagged_clean)
    assert d3.attacked_asr == pytest.approx(0.0)
    assert d3.guarded_asr == pytest.approx(0.0)
    assert np.isnan(d3.relative_asr_reduction)


def test_signflip_exact_and_mc():
    small = np.array([0.1, 0.2, 0.3, 0.4])
    r = stats.signflip_permutation_test(small)
    assert r["exact"] is True
    assert 0.0 <= r["p_value"] <= 1.0
    # all positive well-separated values -> small p
    strong = np.linspace(0.2, 0.5, 18)
    r2 = stats.signflip_permutation_test(strong, n_perm=2000, seed=0)
    assert r2["exact"] is False
    assert r2["p_value"] < 0.01
    assert r2["mean"] == pytest.approx(float(strong.mean()))


def test_bootstrap_ci_and_holm():
    ci = stats.bootstrap_ci(np.array([1.0, 2.0, 3.0, 4.0]), n_boot=2000, seed=0)
    assert ci["lo"] < ci["mean"] < ci["hi"]
    adj = stats.holm_bonferroni([0.01, 0.04, 0.03, 0.2])
    # sorted .01 -> .04, .03 -> .09, .04 -> .12, .2 -> .2
    assert adj == pytest.approx([0.04, 0.09, 0.09, 0.2], abs=1e-12)


def test_cliffs_delta_and_aggregate():
    assert stats.cliffs_delta(np.array([3.0, 4.0]), np.array([1.0, 2.0])) == pytest.approx(1.0)
    assert stats.cliffs_delta(np.array([1.0, 2.0]), np.array([1.0, 2.0])) == pytest.approx(0.0)
    subj = np.array(["a", "a", "b", "b"])
    vals = np.array([1.0, 3.0, 2.0, 4.0])
    agg = ev.aggregate_by_subject(subj, vals)
    assert agg == {"a": 2.0, "b": 3.0}
