"""Testes das etapas de modelagem: escores, calibração e decomposição viés-variância."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from projeto.analysis import bias_variance
from projeto.evaluation import expected_cost, fit_calibrators, has_proba, proba, raw_scores


def _toy(n: int = 400, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 3)), columns=list("abc"))
    y = pd.Series((X["a"] + rng.normal(size=n) > 0).astype(int))
    return X, y


def test_raw_scores_com_e_sem_probabilidade():
    X, y = _toy()
    lr = LogisticRegression().fit(X, y)
    svm = LinearSVC().fit(X, y)  # sem predict_proba
    assert has_proba(lr) and not has_proba(svm)
    assert raw_scores(lr, X).shape == raw_scores(svm, X).shape == (len(X),)
    assert proba(svm, X) is None and proba(lr, X).shape == (len(X),)


def test_calibradores_devolvem_probabilidades():
    X, y = _toy()
    s = raw_scores(LinearSVC().fit(X, y), X)
    platt, iso = fit_calibrators(s, y)
    for f in (platt, iso):
        p = np.asarray(f(s))
        assert p.shape == (len(X),) and p.min() >= 0 and p.max() <= 1


def test_expected_cost():
    y, p = np.array([0, 1, 1, 0]), np.array([0.9, 0.9, 0.1, 0.1])
    assert expected_cost(y, p, 0.5, c_fp=1, c_fn=5) == (1 + 5) / 4


def test_identidade_vies_variancia():
    X, y = _toy()
    r = bias_variance(LogisticRegression(), X, y, X, y, n_boot=4, seed=0)
    assert abs(r["brier"] - (r["vies2_mais_ruido"] + r["variancia"])) < 1e-10
