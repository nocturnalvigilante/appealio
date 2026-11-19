"""Evaluation metrics: discrimination (AUC), accuracy, calibration (Brier, ECE) and log-loss (cross-entropy)."""
import numpy as np
from sklearn.metrics import roc_auc_score


def ece(y, p, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def auc(y, p) -> float:
    return float(roc_auc_score(y, p)) if len(set(y)) > 1 and len(set(p)) > 1 else 0.5


def log_loss(y, p, eps: float = 1e-6) -> float:
    """Binary cross-entropy in nats: the training loss of the softmax (Lecture 2), used here as a metric."""
    p = np.clip(p, eps, 1 - eps)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def summarize(y, p, boot: bool = False, seed: int = 0) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    out = {"n": len(y), "auc": round(auc(y, p), 3), "acc": round(float(((p >= .5) == y).mean()), 3),
           "brier": round(float(((p - y) ** 2).mean()), 3), "ece": round(ece(y, p), 3),
           "log_loss": round(log_loss(y, p), 3)}
    if boot:
        rng = np.random.default_rng(seed)
        s = [auc(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(1000))]
        out["auc_lo"], out["auc_hi"] = (round(float(x), 3) for x in np.percentile(s, [2.5, 97.5]))
    return out
