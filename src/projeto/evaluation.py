"""Métricas, bootstrap, calibração e limiar de Bayes."""
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


def bayes_threshold(c_fp: float, c_fn: float) -> float:
    """Limiar ótimo p* = c_FP / (c_FP + c_FN) assumindo custo zero para acertos
    e probabilidades calibradas. Derivação: classificar como 1 se p*c_FN > (1-p)*c_FP."""
    return c_fp / (c_fp + c_fn)


def expected_cost(y_true, p, thr, c_fp, c_fn) -> float:
    y_hat = (p >= thr).astype(int)
    fp = ((y_hat == 1) & (y_true == 0)).sum()
    fn = ((y_hat == 0) & (y_true == 1)).sum()
    return (c_fp * fp + c_fn * fn) / len(y_true)


def bootstrap_ci(y_true, p, metric=roc_auc_score, n_boot=1000, alpha=0.05, seed=0):
    rng = np.random.default_rng(seed)
    y_true, p = np.asarray(y_true), np.asarray(p)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue
        vals.append(metric(y_true[idx], p[idx]))
    return np.quantile(vals, [alpha / 2, 1 - alpha / 2])


def summary_metrics(y_true, p, thr=0.5) -> dict:
    return {
        "roc_auc": roc_auc_score(y_true, p),
        "pr_auc": average_precision_score(y_true, p),
        "f1": f1_score(y_true, (p >= thr).astype(int)),
    }


def reliability(y_true, p, n_bins=10):
    return calibration_curve(y_true, p, n_bins=n_bins, strategy="quantile")
