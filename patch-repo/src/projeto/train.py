"""Fase 4: tuning dos modelos base e ensembles.

Random Search + CV estratificada apenas no TREINO; seleção do campeão na VALIDAÇÃO.
O conjunto de teste não é carregado nesta etapa.
Saídas: reports/tables/validacao.csv, cv_<modelo>.csv, campeao.json e
        reports/models/<modelo>.joblib (não versionado).
"""
from __future__ import annotations

import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from projeto.config import ROOT
from projeto.data import load_raw, load_splits
from projeto.evaluation import raw_scores
from projeto.features import group_rare_levels, split_xy
from projeto.models import PARAM_SPACES, SEARCH_ITER, SEARCH_ITER_QUICK, build_models
from projeto.protocol import make_search

TAB = ROOT / "reports" / "tables"
MOD = ROOT / "reports" / "models"

ORDER = ["baseline_prior", "logreg_l2", "logreg_l1", "cart", "svm_rbf",
         "bagging_cart", "random_forest", "xgboost", "lightgbm"]
ENSEMBLES = ["bagging_cart", "random_forest", "xgboost", "lightgbm"]
BOOSTING = ["xgboost", "lightgbm"]


def _partitions(cfg):
    return load_splits(group_rare_levels(load_raw(cfg)), cfg)


def load_train_val(cfg):
    """((Xtr, ytr), (Xva, yva)). O teste é descartado aqui de propósito."""
    train, val, _ = _partitions(cfg)
    return split_xy(train, cfg), split_xy(val, cfg)


def load_test(cfg):
    """(Xte, yte). Só deve ser chamado na etapa `final`."""
    _, _, test = _partitions(cfg)
    return split_xy(test, cfg)


def load_fitted(names=None) -> dict:
    out = {}
    for path in sorted(MOD.glob("*.joblib")):
        if names is None or path.stem in names:
            out[path.stem] = joblib.load(path)
    if not out:
        raise FileNotFoundError("Nenhum modelo em reports/models. Rode: --stage models")
    return out


def _fmt(v) -> str:
    if isinstance(v, float | np.floating):
        return f"{float(v):.4g}"
    return str(v)


def _params_str(params: dict) -> str:
    return ", ".join(f"{k.split('__', 1)[-1]}={_fmt(v)}" for k, v in params.items()) or "-"


def run_models(cfg: dict, quick: bool = False, only: list[str] | None = None) -> pd.DataFrame:
    (Xtr, ytr), (Xva, yva) = load_train_val(cfg)
    models = build_models(cfg)
    iters = SEARCH_ITER_QUICK if quick else SEARCH_ITER
    TAB.mkdir(parents=True, exist_ok=True)
    MOD.mkdir(parents=True, exist_ok=True)

    rows = []
    for name in ORDER:
        if only and name not in only:
            continue
        t0 = time.perf_counter()
        if name in PARAM_SPACES:
            search = make_search(models[name], PARAM_SPACES[name], cfg, n_iter=iters[name])
            search.fit(Xtr, ytr)
            est, params = search.best_estimator_, search.best_params_
            cv_auc = float(search.best_score_)
            cv_std = float(search.cv_results_["std_test_score"][search.best_index_])
            refit = float(search.refit_time_)
            (pd.DataFrame(search.cv_results_).drop(columns=["params"])
             .to_csv(TAB / f"cv_{name}.csv", index=False))
        else:
            est, params, cv_auc, cv_std = models[name].fit(Xtr, ytr), {}, np.nan, np.nan
            refit = time.perf_counter() - t0
        total = time.perf_counter() - t0

        s_tr, s_va = raw_scores(est, Xtr), raw_scores(est, Xva)
        auc_tr, auc_va = roc_auc_score(ytr, s_tr), roc_auc_score(yva, s_va)
        rows.append({"modelo": name, "auc_cv": cv_auc, "auc_cv_std": cv_std,
                     "auc_treino": auc_tr, "auc_val": auc_va, "lacuna": auc_tr - auc_va,
                     "pr_auc_val": average_precision_score(yva, s_va),
                     "tempo_busca_s": total, "tempo_refit_s": refit,
                     "params": _params_str(params)})
        joblib.dump(est, MOD / f"{name}.joblib")
        print(f"{name:15s} AUC cv={cv_auc:.4f}  treino={auc_tr:.4f}  val={auc_va:.4f}  "
              f"({total:.0f}s)", flush=True)

    new = pd.DataFrame(rows).set_index("modelo")
    path = TAB / "validacao.csv"
    if path.exists():  # permite rodar só alguns modelos (--only) sem perder os outros
        old = pd.read_csv(path, index_col=0)
        new = pd.concat([old.drop(index=new.index, errors="ignore"), new])
    new = new.reindex([m for m in ORDER if m in new.index])
    new.to_csv(path)

    cand = new.drop(index="baseline_prior", errors="ignore")
    ens = new.loc[[m for m in ENSEMBLES if m in new.index]]
    champ = {"campeao": cand["auc_val"].idxmax(), "auc_val": float(cand["auc_val"].max()),
             "melhor_ensemble": ens["auc_val"].idxmax() if len(ens) else None}
    (TAB / "campeao.json").write_text(json.dumps(champ, indent=2), encoding="utf-8")
    print("Campeão (validação):", champ)
    return new
