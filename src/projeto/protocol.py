"""Protocolo experimental: split salvo, validação cruzada e auditoria.

A Fase 3 não treina modelos. O objetivo é garantir que:

- o split da Fase 1 seja reutilizado por índice;
- o pré-processamento seja ajustado apenas no treino;
- a validação cruzada ocorra apenas dentro do treino;
- o conjunto de teste permaneça intocado.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

from projeto.config import ROOT
from projeto.data import load_raw, load_splits, split_summary
from projeto.features import build_preprocessor, feature_columns, group_rare_levels, split_xy
from projeto.models import PARAM_SPACES, SEARCH_ITER, SEARCH_ITER_QUICK

TAB_DIR = ROOT / "reports" / "tables"
SCORING = "roc_auc"


def make_cv(cfg: dict) -> StratifiedKFold:
    """CV estratificada e reproduzível, usada apenas dentro do treino."""
    return StratifiedKFold(
        n_splits=cfg["cv"]["n_splits"],
        shuffle=True,
        random_state=cfg["seed"],
    )


def make_search(
    estimator,
    param_distributions: dict,
    cfg: dict,
    n_iter: int | None = None,
    scoring: str = SCORING,
) -> RandomizedSearchCV:
    """Fábrica do Random Search; não executa o ajuste."""
    n_iter = cfg["cv"]["n_iter_search"] if n_iter is None else n_iter
    return RandomizedSearchCV(
        estimator=estimator,
        param_distributions=param_distributions,
        n_iter=n_iter,
        scoring=scoring,
        cv=make_cv(cfg),
        random_state=cfg["seed"],
        n_jobs=-1,
        refit=True,
        return_train_score=True,
        error_score="raise",
    )


def _onehot_categories(pre, columns: list[str]) -> dict[str, list[str]]:
    pipe = pre.named_transformers_["nom"]
    onehot = pipe.named_steps["onehot"]
    return {
        col: [str(value) for value in categories]
        for col, categories in zip(columns, onehot.categories_)
    }


def audit_leakage(train: pd.DataFrame, val: pd.DataFrame, cfg: dict) -> dict:
    """Ajusta o pré-processamento no treino e audita invariantes anti-vazamento.

    O conjunto de teste não é recebido de propósito: ele não deve ser
    transformado nem usado em nenhuma decisão desta fase.
    """
    data = cfg["data"]
    target = data["target"]
    numeric = list(data["numeric_cols"])
    ordinal = list(data["ordinal_cols"])
    nominal = list(data["nominal_cols"])

    X_train, y_train = split_xy(train, cfg)
    X_val, y_val = split_xy(val, cfg)

    expected = feature_columns(cfg)
    checks: dict[str, bool] = {
        "features_sem_id": "ID" not in X_train.columns,
        "features_sem_alvo": target not in X_train.columns,
        "d_informativo_23": len(expected) == 23,
        "mesmas_colunas_treino_val": list(X_train.columns) == list(X_val.columns),
    }

    pre = build_preprocessor(cfg, scale=True)
    pre.fit(X_train, y_train)
    Z_train = pre.transform(X_train)
    Z_val = pre.transform(X_val)

    checks["sem_nan_no_transform"] = bool(
        np.isfinite(Z_train.to_numpy()).all() and np.isfinite(Z_val.to_numpy()).all()
    )
    checks["dimensao_preservada"] = Z_train.shape[1] == Z_val.shape[1]

    scaler_means = {
        "num": np.asarray(
            pre.named_transformers_["num"].named_steps["scaler"].mean_, dtype=float
        ),
        "ord": np.asarray(
            pre.named_transformers_["ord"].named_steps["scaler"].mean_, dtype=float
        ),
    }
    train_means = {
        "num": X_train[numeric].mean().to_numpy(dtype=float),
        "ord": X_train[ordinal].mean().to_numpy(dtype=float),
    }
    checks["scaler_ajustado_no_treino"] = bool(
        np.allclose(train_means["num"], scaler_means["num"])
        and np.allclose(train_means["ord"], scaler_means["ord"])
    )

    categories = _onehot_categories(pre, nominal)
    train_categories = {
        col: sorted(X_train[col].astype(str).unique().tolist()) for col in nominal
    }
    checks["onehot_ajustado_no_treino"] = bool(categories == train_categories)

    expected_out = len(numeric) + len(ordinal) + sum(len(c) for c in categories.values())
    checks["dimensao_esperada"] = Z_train.shape[1] == expected_out

    feature_names = list(pre.get_feature_names_out())
    checks["nomes_de_colunas_unicos"] = len(feature_names) == len(set(feature_names))

    full = pd.concat([X_train, X_val], axis=0)
    full_means = {
        "num": full[numeric].mean().to_numpy(dtype=float),
        "ord": full[ordinal].mean().to_numpy(dtype=float),
    }
    diffs = {
        kind: float(np.max(np.abs(scaler_means[kind] - full_means[kind])))
        for kind in ("num", "ord")
    }

    return {
        "passed": all(checks.values()),
        "checks": checks,
        "n_features_in": int(X_train.shape[1]),
        "n_features_out": int(Z_train.shape[1]),
        "feature_names_out": feature_names,
        "numeric": numeric,
        "ordinal": ordinal,
        "nominal": nominal,
        "onehot_categories": categories,
        "diagnostics": {
            "scaler_mean_max_abs_diff_train_vs_trainval": diffs,
            "train_positive_rate": float(y_train.mean()),
            "val_positive_rate": float(y_val.mean()),
        },
    }


def _json_default(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Tipo não serializável: {type(obj)!r}")


def _write_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=_json_default),
        encoding="utf-8",
    )


def run_protocol(cfg: dict, verbose: bool = True) -> dict:
    """Executa a auditoria da Fase 3 e grava os artefatos."""
    target = cfg["data"]["target"]
    df = group_rare_levels(load_raw(cfg))
    train, val, test = load_splits(df, cfg)

    summary = split_summary(train, val, test, target)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(TAB_DIR / "split_summary.csv", index=False, encoding="utf-8")

    audit = audit_leakage(train, val, cfg)

    payload = {
        "seed": cfg["seed"],
        "data": {
            "n": len(df),
            "d": len(feature_columns(cfg)),
            "target": target,
            "positive_rate": float(df[target].mean()),
        },
        "split": summary.to_dict(orient="records"),
        "cv": {
            "n_splits": cfg["cv"]["n_splits"],
            "shuffle": True,
            "scoring": SCORING,
        },
        "search": {
            "method": "RandomizedSearchCV",
            "n_iter_fast": SEARCH_ITER,
            "n_iter_quick": SEARCH_ITER_QUICK,
            "param_names": {name: sorted(space) for name, space in PARAM_SPACES.items()},
        },
        "encoding": {
            "n_features_in": audit["n_features_in"],
            "n_features_out": audit["n_features_out"],
            "feature_names_out": audit["feature_names_out"],
            "onehot_categories": audit["onehot_categories"],
        },
        "leakage_audit": audit,
        "test_policy": (
            "O teste é carregado apenas para metadados (N e taxa do alvo); "
            "não é transformado nem usado em decisões de modelagem."
        ),
    }
    _write_json(payload, TAB_DIR / "protocol_summary.json")

    if verbose:
        print("Split (estratificado 60/20/20, seed=42):")
        for row in summary.to_dict(orient="records"):
            print(
                f"  {row['split']:5s}: n={row['n']:,} | "
                f"positivos={row['positives']:,} ({row['positive_rate']:.2%})"
            )
        print(
            f"Features: {audit['n_features_in']} -> {audit['n_features_out']} "
            "depois do encoding"
        )
        print(f"CV: {cfg['cv']['n_splits']}-fold estratificado | scoring={SCORING}")
        status = "OK" if audit["passed"] else "FALHOU"
        print(f"Auditoria anti-vazamento: {status}")
        if not audit["passed"]:
            failures = [name for name, ok in audit["checks"].items() if not ok]
            print(f"  Checagens com falha: {failures}")
        print(
            "Artefatos: reports/tables/protocol_summary.json, "
            "reports/tables/split_summary.csv"
        )

    return payload
