"""Drift rule (appealio/monitor.py)."""
import numpy as np

from appealio import monitor


def test_ok_when_calibrated():
    rng = np.random.default_rng(0)
    p = rng.random(2000)
    y = (rng.random(2000) < p).astype(float)
    assert monitor.check(y, p)["action"] == "OK"


def test_recalibrate_on_base_rate_shift():
    rng = np.random.default_rng(0)
    p = rng.random(2000)
    y = (rng.random(2000) < np.clip(p + .2, 0, 1)).astype(float)  # outcomes drift upward
    m = monitor.check(y, p)
    assert m["action"].startswith("RECALIBRATE") and m["citl_gap"] < -monitor.CITL_MAX


def test_review_when_ranking_breaks_and_wait_when_small():
    rng = np.random.default_rng(0)
    p = np.full(500, .5) + rng.normal(0, .01, 500)
    y = rng.integers(0, 2, 500).astype(float)
    assert "REVIEW" in monitor.check(y, p)["action"]
    assert monitor.check(y[:10], p[:10])["action"].startswith("WAIT")
