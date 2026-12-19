"""Synthetic-data tests for TRF, attacks, splits and the runtime guard.

These tests check mechanics and gradient flow only; they say nothing about
performance on real EEG.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from hearguard.attacks import (
    AttackBudget,
    matched_random_noise,
    pgd_attack,
    poison_envelopes,
    poison_labels,
    universal_perturbation,
)
from hearguard.guard import FEATURE_NAMES, RuntimeGuard, extract_guard_features, features_to_vector
from hearguard.models import (
    AADMatchClassifier,
    EEGNetClassifier,
    TRFDecoder,
    margin_objective,
    pearson,
)
from hearguard.signal import bandpass_filter, psr_db, rms
from hearguard.splits import assert_disjoint, loso_folds, make_split, make_splits


# ---------------------------------------------------------------- synthetic TRF data
def _synthetic_trf(seed=0, n_trials=24, channels=2, t=4096, fs=256.0):
    rng = np.random.default_rng(seed)
    raw = rng.standard_normal((n_trials, t))
    env = bandpass_filter(raw, fs, 0.5, 4.0)
    env = (env - env.mean(axis=-1, keepdims=True))
    env /= env.std(axis=-1, keepdims=True) + 1e-12
    # EEG is a delayed, channel-weighted copy of the envelope plus noise.
    eeg = np.zeros((n_trials, channels, t))
    delay = 12
    for ch, weight in enumerate((1.0, -0.7)):
        eeg[:, ch, delay:] = weight * env[:, :-delay]
    eeg += 0.5 * rng.standard_normal(eeg.shape)
    eeg = bandpass_filter(eeg, fs, 0.5, 8.0)
    return eeg.astype(np.float32), env.astype(np.float32)


def test_trf_learns_synthetic_coupling():
    fs = 256.0
    eeg, env = _synthetic_trf(seed=1, n_trials=20, t=2048)
    dec = TRFDecoder(fs=fs, lags_s=(0.0, 0.2), n_lags=16)
    dec.fit(eeg[:14], env[:14], eeg[14:17], env[14:17])
    assert dec.score(eeg[17:], env[17:]) > 0.4

    rng = np.random.default_rng(9)
    env0 = env[17:19]
    env1 = bandpass_filter(rng.standard_normal(env0.shape), fs, 0.5, 4.0).astype(np.float32)
    for i in range(2):
        scores = dec.decide(eeg[17 + i], np.stack([env0[i], env1[i]]))
        assert int(scores.argmax()) == 0
        assert float(dec.margin(eeg[17 + i], env0[i], env1[i])) > 0


def test_trf_alpha_selection_runs():
    eeg, env = _synthetic_trf(seed=2, n_trials=8, t=1024)
    dec = TRFDecoder(fs=256.0, lags_s=(0.0, 0.1), n_lags=8, alphas=(0.1, 10.0))
    dec.fit(eeg[:5], env[:5], eeg[5:7], env[5:7])
    assert dec.alpha in (0.1, 10.0)


def test_trf_uses_post_stimulus_lags():
    """The decoder must look at EEG *after* the envelope (neural response latency)."""
    eeg, env = _synthetic_trf(seed=5, n_trials=16, t=2048)
    dec = TRFDecoder(fs=256.0, lags_s=(0.0, 0.2), n_lags=16).fit(
        eeg[:10], env[:10], eeg[10:13], env[10:13]
    )
    w = dec.w.detach().numpy().reshape(len(dec.lags), -1)
    peak = int(dec.lags[int(np.argmax(np.linalg.norm(w, axis=1)))])
    # synthetic data were generated with a 12-sample (47 ms) EEG delay
    assert 8 <= peak <= 16
    assert dec.score(eeg[13:], env[13:]) > 0.8


def test_trf_ragged_trials_fit_and_decide_batch():
    fs = 256.0
    eeg, env = _synthetic_trf(seed=4, n_trials=8, t=1536)
    eeg_list = [eeg[i, :, : 1024 + (i % 3) * 200] for i in range(8)]
    env_list = [env[i, : 1024 + (i % 3) * 200] for i in range(8)]
    dec = TRFDecoder(fs=fs, lags_s=(0.0, 0.2), n_lags=16, alphas=(0.1, 10.0))
    dec.fit_trials(eeg_list[:5], env_list[:5], eeg_list[5:7], env_list[5:7])
    assert dec.alpha in (0.1, 10.0)
    # batch decision on aligned windows
    xb = torch.tensor(eeg[5:7])
    env0 = torch.tensor(env[5:7])
    rng = np.random.default_rng(0)
    env1 = torch.tensor(bandpass_filter(rng.standard_normal(env[5:7].shape), fs, 0.5, 4.0).astype(np.float32))
    scores = dec.decide_batch(xb, torch.stack([env0, env1], dim=1))
    assert scores.shape == (2, 2)
    assert (scores[:, 0] > scores[:, 1]).all()


def test_margin_objective_is_differentiable():
    fs = 256.0
    eeg, env = _synthetic_trf(seed=3, n_trials=10, t=1024)
    dec = TRFDecoder(fs=fs, lags_s=(0.0, 0.2), n_lags=16).fit(eeg[:8], env[:8])
    x = torch.tensor(eeg[8:10], requires_grad=True)
    obj = margin_objective(dec, torch.tensor(env[8]), torch.tensor(env[9]))
    vals = obj(x)
    assert vals.shape == (2,)
    vals.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_pgd_matches_budget_and_increases_objective():
    fs = 256.0
    eeg, env = _synthetic_trf(seed=4, n_trials=12, t=2048)
    dec = TRFDecoder(fs=fs, lags_s=(0.0, 0.2), n_lags=16).fit(eeg[:8], env[:8])
    x = torch.tensor(eeg[8:12])
    env_att = torch.tensor(env[8:12])
    env_un = torch.flip(env_att, dims=[0])
    # per-trial paired envelopes: build objective that compares each trial to the
    # other trial's envelope as distractor
    att = env_att
    una = torch.roll(env_att, shifts=1, dims=0)

    def objective(z):
        rec = dec.reconstruct(z)
        c_att = pearson(dec._target(att), rec, dim=-1)
        c_una = pearson(dec._target(una), rec, dim=-1)
        return c_una - c_att

    budget = AttackBudget(psr_db=-10.0, band_hz=(1.0, 8.0))
    before = float(objective(x).mean())
    x_adv, info = pgd_attack(objective, x, fs, budget, steps=15, generator=torch.Generator().manual_seed(0))
    after = float(objective(x_adv).detach().mean())
    assert after > before
    assert info["psr_db_mean"] == pytest.approx(-10.0, abs=0.05)
    measured = 20 * np.log10(rms((x_adv - x).numpy()) / rms(x.numpy()))
    assert measured == pytest.approx(-10.0, abs=0.05)


def test_matched_noise_matches_band_and_psr():
    rng = np.random.default_rng(0)
    fs = 256.0
    x = torch.tensor(bandpass_filter(rng.standard_normal((3, 2, 2048)), fs, 0.5, 8.0).astype(np.float32))
    budget = AttackBudget(-20.0, (1.0, 8.0))
    xn = matched_random_noise(x, fs, budget, seed=1)
    d = (xn - x).numpy()
    assert psr_db(d, x.numpy()) == pytest.approx(-20.0, abs=0.05)


def test_universal_perturbation_shape_and_budget():
    rng = np.random.default_rng(0)
    x = torch.tensor(rng.standard_normal((6, 2, 1024)).astype(np.float32))

    def objective(z):
        # push channel 0 amplitude up
        return (z[:, 0] ** 2).mean(dim=-1)

    budget = AttackBudget(-10.0, (1.0, 8.0))
    delta, info = universal_perturbation(
        objective, x, 256.0, budget, steps=5, generator=torch.Generator().manual_seed(0)
    )
    assert delta.shape == (2, 1024)
    assert info["psr_db"] == pytest.approx(-10.0, abs=0.1)


def test_poisoning_counts_and_swaps():
    y = np.array([0, 1, 0, 1, 1, 0, 1, 0, 1, 0])
    out, idx = poison_labels(y, 0.3, seed=0)
    assert idx.size == 3
    assert np.array_equal(np.where(out != y)[0], idx)
    env_a = np.arange(20).reshape(5, 4)
    env_b = -env_a
    corrupted, pidx = poison_envelopes(env_a, env_b, 0.4, seed=0)
    assert pidx.size == 2
    for i in pidx:
        assert np.array_equal(corrupted[i], env_b[i])


def test_splits_disjoint_deterministic_and_loso():
    s1 = make_split(40, seed=7, subject="S1")
    s2 = make_split(40, seed=7, subject="S1")
    assert s1 == s2
    assert_disjoint(s1)
    assert len(s1.train) + len(s1.val) + len(s1.test) == 40
    assert len(s1.test) >= 1 and len(s1.val) >= 1
    with pytest.raises(ValueError):
        make_split(2, seed=0)
    splits = make_splits({"A": 20, "B": 25}, seed=3)
    assert [s.subject for s in splits] == ["A", "B"]
    folds = loso_folds(["A", "B", "C"])
    assert len(folds) == 3
    assert all(t not in train for train, t in folds)


def test_guard_features_and_calibration():
    rng = np.random.default_rng(0)
    fs = 256.0
    x = rng.standard_normal((4, 512))
    feats = extract_guard_features(x, fs, decision_scores=np.array([0.4, 0.1]))
    assert set(feats) == set(FEATURE_NAMES)
    vec = features_to_vector(feats)
    assert vec.shape == (len(FEATURE_NAMES),)
    assert np.isfinite(vec).all()

    # synthetic detector problem: clean vs elevated noise
    X_clean = rng.standard_normal((200, len(FEATURE_NAMES)))
    X_anom = rng.standard_normal((200, len(FEATURE_NAMES))) + 2.0
    guard = RuntimeGuard().fit(np.vstack([X_clean, X_anom]), np.r_[np.zeros(200), np.ones(200)])
    guard.calibrate(X_clean[:100], max_clean_abstention=0.15)
    clean_abstention = guard.flags(X_clean[100:]).mean()
    assert clean_abstention <= 0.25
    assert guard.flags(X_anom[:100]).mean() > 0.8


def test_eegnet_forward_and_gradient():
    rng = np.random.default_rng(0)
    clf = EEGNetClassifier(n_channels=3, F1=4, F2=8, temporal_kernel=16, spatial_kernel=4,
                           max_epochs=2, batch_size=4, patience=2, seed=0)
    # input scaler is normally set during fit(); set it explicitly for this unit check
    clf.mean = torch.zeros(1, 3, 1)
    clf.std = torch.ones(1, 3, 1)
    x = torch.tensor(rng.standard_normal((4, 3, 256)).astype(np.float32))
    logits = clf.differentiable_logits(x)
    assert logits.shape == (4, 2)
    logits.sum().backward()
    assert clf.net.fc.weight.grad is not None


def test_match_mismatch_forward_and_pgd_objective_improves():
    from hearguard.attacks import classifier_flip_objective

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    clf = AADMatchClassifier(n_channels=2, F1=4, F2=8, temporal_kernel=16,
                             spatial_kernel=4, max_epochs=1, batch_size=4, patience=1, seed=0)
    x = rng.standard_normal((8, 2, 512)).astype(np.float32)
    env = rng.standard_normal((8, 2, 512)).astype(np.float32)
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    clf.fit(x[:4], env[:4], y[:4], x[4:], env[4:], y[4:])
    logits = clf.differentiable_logits(torch.tensor(x[4:]), torch.tensor(env[4:]))
    assert logits.shape == (4, 2)
    logits.sum().backward()
    assert clf.net.eeg_encoder.proj.weight.grad is not None

    xb = torch.tensor(x[4:])
    envb = torch.tensor(env[4:])
    yb = torch.tensor(y[4:])
    objective = classifier_flip_objective(clf, envb, yb)
    budget = AttackBudget(psr_db=-10.0, band_hz=(1.0, 8.0))
    before = float(objective(xb).detach().mean())
    x_adv, info = pgd_attack(objective, xb, 256.0, budget, steps=10,
                             generator=torch.Generator().manual_seed(0))
    after = float(objective(x_adv).detach().mean())
    assert after > before
    assert info["psr_db_mean"] == pytest.approx(-10.0, abs=0.05)
    assert clf.predict(x_adv, envb).shape == (4,)
