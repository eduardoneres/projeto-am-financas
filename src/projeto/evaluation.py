"""Métricas, bootstrap, calibração e limiar de Bayes."""
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)


def bayes_threshold(c_fp: float, c_fn: float) -> float:
    """Limiar ótimo p* = c_FP / (c_FP + c_FN) assumindo custo zero para acertos
    e probabilidades calibradas. Derivação: classificar como 1 se p*c_FN > (1-p)*c_FP."""
    return c_fp / (c_fp + c_fn)


def expected_cost(y_true, p, thr, c_fp, c_fn) -> float:
    y_true, p = np.asarray(y_true), np.asarray(p)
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
        "f1": f1_score(y_true, (np.asarray(p) >= thr).astype(int)),
    }


def reliability(y_true, p, n_bins=10):
    return calibration_curve(y_true, p, n_bins=n_bins, strategy="quantile")


# ---------- utilitários para modelos com e sem probabilidade (p.ex. SVM RBF) ----------
def has_proba(model) -> bool:
    return hasattr(model, "predict_proba")


def raw_scores(model, X) -> np.ndarray:
    """Escore contínuo: logit(p) se o modelo dá probabilidade; senão decision_function."""
    if has_proba(model):
        p = np.clip(model.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))
    return model.decision_function(X)


def proba(model, X):
    return model.predict_proba(X)[:, 1] if has_proba(model) else None


def fit_calibrators(s_val, y_val):
    """Platt (sigmoide sobre o escore) e isotônica, ajustadas na VALIDAÇÃO.

    Retorna duas funções escore -> probabilidade calibrada.
    """
    s_val = np.asarray(s_val)
    platt = LogisticRegression(C=1e6).fit(s_val.reshape(-1, 1), y_val)
    iso = IsotonicRegression(out_of_bounds="clip").fit(s_val, y_val)
    return (lambda s: platt.predict_proba(np.asarray(s).reshape(-1, 1))[:, 1]), iso.predict


def brier(y_true, p) -> float:
    return float(brier_score_loss(y_true, p))
