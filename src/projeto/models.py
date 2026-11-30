"""Definições de pipelines e espaços de busca.

Nenhum modelo é treinado aqui: o módulo apenas monta os estimadores e os
espaços usados na Fase 4. Todo pré-processamento fica dentro do ``Pipeline``,
portanto é ajustado apenas no treino.
"""
from __future__ import annotations

from lightgbm import LGBMClassifier
from scipy.stats import loguniform
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from projeto.features import build_preprocessor


def _pipeline(cfg: dict, estimator, scale: bool) -> Pipeline:
    return Pipeline([("prep", build_preprocessor(cfg, scale=scale)), ("model", estimator)])


def build_models(cfg: dict) -> dict[str, Pipeline]:
    """Pipelines completos (pré-processamento + estimador), sem treinar."""
    seed = cfg["seed"]
    return {
        "baseline_prior": _pipeline(cfg, DummyClassifier(strategy="prior"), scale=False),
        "logreg_l2": _pipeline(
            cfg,
            LogisticRegression(penalty="l2", max_iter=2000, random_state=seed),
            scale=True,
        ),
        "logreg_l1": _pipeline(
            cfg,
            LogisticRegression(penalty="l1", solver="saga", max_iter=5000, random_state=seed),
            scale=True,
        ),
        "cart": _pipeline(cfg, DecisionTreeClassifier(random_state=seed), scale=False),
        "svm_rbf": _pipeline(
            cfg,
            SVC(kernel="rbf", probability=False, cache_size=2000, random_state=seed),
            scale=True,
        ),
        "bagging_cart": _pipeline(
            cfg,
            BaggingClassifier(
                estimator=DecisionTreeClassifier(random_state=seed),
                n_estimators=200,
                random_state=seed,
                n_jobs=1,
            ),
            scale=False,
        ),
        "random_forest": _pipeline(
            cfg,
            RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=1),
            scale=False,
        ),
        "xgboost": _pipeline(
            cfg,
            XGBClassifier(
                eval_metric="logloss",
                tree_method="hist",
                random_state=seed,
                n_jobs=1,
            ),
            scale=False,
        ),
        "lightgbm": _pipeline(
            cfg,
            LGBMClassifier(
                random_state=seed,
                n_jobs=1,
                verbose=-1,
                subsample_freq=1,
            ),
            scale=False,
        ),
    }


# Espaços de busca (Random Search). Distribuições contínuas usam log-uniforme.
PARAM_SPACES: dict[str, dict] = {
    "logreg_l2": {"model__C": loguniform(1e-3, 1e2)},
    "logreg_l1": {"model__C": loguniform(1e-3, 1e2)},
    "cart": {
        "model__max_depth": [2, 3, 5, 8, 12, None],
        "model__min_samples_leaf": [1, 5, 20, 50, 100],
        "model__criterion": ["gini", "entropy"],
        "model__ccp_alpha": [0.0, 1e-4, 1e-3],
    },
    "svm_rbf": {
        "model__C": [0.1, 1.0, 10.0],
        "model__gamma": ["scale", 0.01, 0.03],
    },
    "bagging_cart": {
        "model__n_estimators": [100, 200, 400],
        "model__max_samples": [0.7, 0.9, 1.0],
        "model__max_features": [0.5, 0.8, 1.0],
        "model__estimator__max_depth": [None, 8, 16],
    },
    "random_forest": {
        "model__n_estimators": [150, 300, 600],
        "model__max_depth": [None, 8, 16],
        "model__max_features": ["sqrt", 0.3, 0.5],
        "model__min_samples_leaf": [1, 5, 20],
    },
    "xgboost": {
        "model__n_estimators": [200, 400, 800],
        "model__max_depth": [2, 3, 4, 6],
        "model__learning_rate": loguniform(0.01, 0.3),
        "model__subsample": [0.7, 0.9, 1.0],
        "model__colsample_bytree": [0.6, 0.8, 1.0],
        "model__min_child_weight": [1, 5, 20],
        "model__reg_lambda": [1.0, 5.0, 20.0],
    },
    "lightgbm": {
        "model__n_estimators": [200, 400, 800],
        "model__num_leaves": [7, 15, 31],
        "model__learning_rate": loguniform(0.01, 0.3),
        "model__min_child_samples": [20, 50, 100],
        "model__subsample": [0.7, 0.9, 1.0],
        "model__colsample_bytree": [0.6, 0.8, 1.0],
    },
}

# Perfil rápido, dimensionado para caber em ~30 min de execução total.
SEARCH_ITER: dict[str, int] = {
    "logreg_l2": 12,
    "logreg_l1": 10,
    "cart": 12,
    "svm_rbf": 6,
    "bagging_cart": 6,
    "random_forest": 8,
    "xgboost": 12,
    "lightgbm": 10,
}

# Perfil de fumaça para validar o fluxo sem gastar tempo.
SEARCH_ITER_QUICK: dict[str, int] = {name: 2 for name in SEARCH_ITER}
