"""Evaluation metrics (appealio/metrics.py) against hand-computed and sklearn values."""
import numpy as np
import pytest
from sklearn.metrics import log_loss as sk_log_loss
from sklearn.metrics import roc_auc_score

from appealio import metrics


def test_auc_perfect_inverted_and_ties():
    y = np.array([0, 0, 1, 1])
    assert metrics.auc(y, np.array([.1, .2, .8, .9])) == 1.0
    assert metrics.auc(y, np.array([.9, .8, .2, .1])) == 0.0
    assert metrics.auc(y, np.array([.5, .5, .5, .5])) == 0.5          # constant prediction -> 0.5 guard
    assert metrics.auc(np.array([1, 1, 1]), np.array([.1, .2, .3])) == 0.5  # one class -> 0.5 guard


def test_auc_matches_sklearn():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    p = np.clip(y * .3 + rng.random(500) * .7, 0, 1)
    assert metrics.auc(y, p) == pytest.approx(roc_auc_score(y, p))


def test_ece_zero_when_calibrated_per_bin():
    # in each bin the mean prediction equals the observed rate
    p = np.array([.25] * 4 + [.75] * 4)
    y = np.array([1, 0, 0, 0, 1, 1, 1, 0])
    assert metrics.ece(y, p) == pytest.approx(0.0)


def test_ece_hand_computed():
    p = np.array([.9, .9, .1, .1])
    y = np.array([0, 0, 1, 1])        # maximally wrong: |0.9-0| and |0.1-1|, each bin half the mass
    assert metrics.ece(y, p) == pytest.approx(0.9)


def test_log_loss_matches_sklearn_and_clips():
    y = np.array([1, 0, 1, 0])
    p = np.array([.8, .3, .6, .1])
    assert metrics.log_loss(y, p) == pytest.approx(sk_log_loss(y, p))
    assert np.isfinite(metrics.log_loss(np.array([1]), np.array([0.0])))  # p=0 for a positive is clipped
    assert metrics.log_loss(np.array([1]), np.array([0.0])) == pytest.approx(-np.log(1e-6))


def test_summarize_bootstrap_ci_brackets_point():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    p = np.clip(y * .4 + rng.random(300) * .6, 0, 1)
    s = metrics.summarize(y, p, boot=True)
    assert s["auc_lo"] <= s["auc"] <= s["auc_hi"]
    assert set(s) >= {"n", "auc", "acc", "brier", "ece", "log_loss"}
