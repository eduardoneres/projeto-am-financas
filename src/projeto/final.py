"""Fases 5-6: avaliação no teste (aberta UMA vez), calibração, limiar de Bayes e interpretabilidade.

Protocolo: o campeão é escolhido na validação (etapa `models`); os calibradores e o limiar
empírico são ajustados na validação; o teste só mede o resultado final.
Para impedir reabrir o teste sem querer, a etapa grava reports/tables/teste_aberto.json
e exige --force para rodar de novo.
"""
from __future__ import annotations

import json
import time
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
from sklearn.metrics import (PrecisionRecallDisplay, RocCurveDisplay,
                             accuracy_score, average_precision_score, f1_score,
                             roc_auc_score)

from projeto import evaluation as ev
from projeto.analysis import save_fig
from projeto.train import TAB, load_fitted, load_test, load_train_val

FLAG = TAB / "teste_aberto.json"


def _raw_name(name: str, nominal: list[str]) -> str:
    """'num__LIMIT_BAL' -> 'LIMIT_BAL';  'nom__EDUCATION_2' -> 'EDUCATION'."""
    n = name.split("__", 1)[1]
    for c in nominal:
        if n.startswith(c + "_"):
            return c
    return n


def _importances(tree, lin, Xva, yva, nominal, seed, n_rep) -> pd.DataFrame:
    tnames = [_raw_name(n, nominal) for n in tree["prep"].get_feature_names_out()]
    mdi = pd.Series(tree["model"].feature_importances_, index=tnames).groupby(level=0).sum()
    res = permutation_importance(tree, Xva, yva, scoring="roc_auc", n_repeats=n_rep,
                                 random_state=seed, n_jobs=-1)
    mda = pd.Series(res.importances_mean, index=Xva.columns)
    lnames = [_raw_name(n, nominal) for n in lin["prep"].get_feature_names_out()]
    coef = pd.Series(np.abs(lin["model"].coef_.ravel()), index=lnames).groupby(level=0).sum()
    df = pd.DataFrame({"MDI": mdi, "MDA": mda, "abs_coef_linear": coef}).fillna(0.0)
    for c in ("MDI", "MDA", "abs_coef_linear"):
        df["rank_" + c] = df[c].rank(ascending=False).astype(int)
    return df.sort_values("MDA", ascending=False).rename_axis("atributo")


def run_final(cfg: dict, quick: bool = False, force: bool = False) -> None:
    if FLAG.exists() and not force:
        raise SystemExit(
            f"O teste já foi aberto ({FLAG.name}). Reabrir invalida o protocolo; "
            "use --force só se tiver certeza e registre o motivo no relatório.")
    seed, costs = cfg["seed"], cfg["costs"]
    nominal = list(cfg["data"]["nominal_cols"])
    _, (Xva, yva) = load_train_val(cfg)
    Xte, yte = load_test(cfg)  # <- único ponto do pipeline que usa o teste
    # O teste já foi lido: registra agora, não só no fim, para que uma falha no meio
    # da execução também bloqueie uma nova abertura sem --force.
    FLAG.write_text(json.dumps({"aberto_em": datetime.now().isoformat(timespec="seconds"),
                                "force": force, "concluido": False}, indent=2), encoding="utf-8")
    fitted = load_fitted()
    val = pd.read_csv(TAB / "validacao.csv", index_col=0)
    info = json.loads((TAB / "campeao.json").read_text())
    champ = info["campeao"]
    print("Campeão escolhido na validação:", champ)

    # 1) Desempenho de todos os modelos no teste ----------------------------------------
    rows, scores = [], {}
    for name, m in fitted.items():
        t0 = time.perf_counter()
        s = ev.raw_scores(m, Xte)
        lat = (time.perf_counter() - t0) / len(Xte) * 1000 * 1000  # ms por 1000 previsões
        y_hat = m.predict(Xte)
        lo, hi = ev.bootstrap_ci(yte, s, n_boot=200 if quick else 1000, seed=seed)
        p = ev.proba(m, Xte)
        rows.append({"modelo": name, "roc_auc": roc_auc_score(yte, s),
                     "pr_auc": average_precision_score(yte, s), "f1": f1_score(yte, y_hat),
                     "acuracia": accuracy_score(yte, y_hat), "auc_ic95_inf": lo,
                     "auc_ic95_sup": hi, "brier": ev.brier(yte, p) if p is not None else np.nan,
                     "latencia_ms_por_1000": lat})
        scores[name] = s
    order = [m for m in val.index if m in fitted]
    test_df = pd.DataFrame(rows).set_index("modelo").loc[order]
    test_df.to_csv(TAB / "teste.csv")
    print(test_df.round(4))

    cost = val[["tempo_busca_s", "tempo_refit_s"]].join(test_df[["latencia_ms_por_1000"]])
    cost.rename_axis("modelo").to_csv(TAB / "custo_computacional.csv")

    show = list(dict.fromkeys([champ, "logreg_l2", "cart", info.get("melhor_ensemble")]))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    for name in show:
        if name in scores:
            RocCurveDisplay.from_predictions(yte, scores[name], ax=a1, name=name)
            PrecisionRecallDisplay.from_predictions(yte, scores[name], ax=a2, name=name)
    a1.set_title("ROC (teste)")
    a2.set_title("Precisão-Recall (teste)")
    save_fig(fig, "roc_pr_teste.png")

    # 2) Calibração (calibradores ajustados na VALIDAÇÃO) ------------------------------
    def calibrated(name):
        m = fitted[name]
        platt, iso = ev.fit_calibrators(ev.raw_scores(m, Xva), yva)
        s_te = ev.raw_scores(m, Xte)
        return m, platt, iso, s_te

    m, platt, iso, s_te = calibrated(champ)
    p_cal = {"platt": platt(s_te), "isotônica": iso(s_te)}
    p_raw = ev.proba(m, Xte)
    if p_raw is not None:
        p_cal = {"sem calibração": p_raw, **p_cal}
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], "k--", label="perfeita")
    for k, p in p_cal.items():
        frac, mean_pred = ev.reliability(yte, p)
        ax.plot(mean_pred, frac, "o-", label=k)
    ax.set(xlabel="probabilidade prevista", ylabel="frequência observada",
           title=f"Confiabilidade no teste ({champ})")
    ax.legend()
    save_fig(fig, "calibracao.png")
    (TAB / "calibracao.json").write_text(json.dumps(
        {k: {"brier": ev.brier(yte, p)} for k, p in p_cal.items()}, indent=2), encoding="utf-8")

    # 3) Decisão pelo Risco de Bayes ---------------------------------------------------
    c_fp, c_fn = costs["c_fp"], costs["c_fn"]
    p_star = ev.bayes_threshold(c_fp, c_fn)
    grid = np.linspace(0.01, 0.99, 99)
    p_va = platt(ev.raw_scores(m, Xva))  # limiar empírico escolhido na VALIDAÇÃO
    thr_emp = float(grid[np.argmin([ev.expected_cost(yva, p_va, t, c_fp, c_fn) for t in grid])])
    pp = p_cal["platt"]
    dec = {"custos": costs, "limiar_bayes_p_star": p_star, "limiar_empirico_validacao": thr_emp,
           "custo_teste_limiar_0.5": ev.expected_cost(yte, pp, 0.5, c_fp, c_fn),
           "custo_teste_limiar_bayes": ev.expected_cost(yte, pp, p_star, c_fp, c_fn),
           "custo_teste_limiar_empirico": ev.expected_cost(yte, pp, thr_emp, c_fp, c_fn)}
    if p_raw is not None:
        dec["custo_teste_bayes_sem_calibrar"] = ev.expected_cost(yte, p_raw, p_star, c_fp, c_fn)
    if "logreg_l2" in fitted and champ != "logreg_l2":
        _, plt_lr, _, s_lr = calibrated("logreg_l2")
        dec["custo_teste_bayes_logreg_l2"] = ev.expected_cost(yte, plt_lr(s_lr), p_star, c_fp, c_fn)
        dec["ganho_custo_campeao_vs_logreg"] = (
            dec["custo_teste_bayes_logreg_l2"] - dec["custo_teste_limiar_bayes"])
    if "baseline_prior" in fitted:
        dec["custo_teste_bayes_baseline"] = ev.expected_cost(
            yte, ev.proba(fitted["baseline_prior"], Xte), p_star, c_fp, c_fn)
    (TAB / "decisao.json").write_text(json.dumps(dec, indent=2), encoding="utf-8")
    print("Decisão:", json.dumps(dec, indent=2))

    chk_path = TAB / "checagem_hipoteses.json"
    chk = json.loads(chk_path.read_text()) if chk_path.exists() else {}
    if "ganho_custo_campeao_vs_logreg" in dec:
        g = dec["ganho_custo_campeao_vs_logreg"]
        chk["criterio5_ganho_some_apos_calibracao_e_limiar"] = {
            "ganho_de_custo_campeao_vs_logreg_no_teste": g, "refuta": bool(g <= 0)}
        chk_path.write_text(json.dumps(chk, indent=2, ensure_ascii=False, default=str),
                            encoding="utf-8")

    # 4) Interpretabilidade: MDI vs MDA vs coeficientes; PDP -----------------------------
    trees = [t for t in ("random_forest", "xgboost", "lightgbm") if t in fitted]
    tree_name = champ if champ in trees else max(trees, key=lambda t: val.loc[t, "auc_val"])
    tree = fitted[tree_name]
    if tree_name == "lightgbm":
        tree["model"].importance_type = "gain"
    imp = _importances(tree, fitted["logreg_l2"], Xva, yva, nominal, seed, 3 if quick else 5)
    imp.to_csv(TAB / "importancias.csv")
    top = imp.head(10)[["MDI", "MDA"]]
    fig, ax = plt.subplots(figsize=(6, 4))
    (top / top.sum()).iloc[::-1].plot.barh(ax=ax)
    ax.set(xlabel="importância normalizada", title=f"MDI vs MDA ({tree_name})")
    save_fig(fig, "importancias_mdi_mda.png")
    top2 = [f for f in imp.index if f not in nominal][:2]

    Xs = Xva.sample(min(4000, len(Xva)), random_state=seed).copy()
    Xs = Xs.astype({c: "float64" for c in Xs.select_dtypes(include="number").columns})
    
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    PartialDependenceDisplay.from_estimator(tree, Xs, top2, ax=ax, grid_resolution=20)
    save_fig(fig, "pdp_top2.png")
    print(f"Interpretabilidade com {tree_name}; top-2 (MDA): {top2}")
    print(imp.round(4).head(10))

    aberto = json.loads(FLAG.read_text(encoding="utf-8"))
    aberto.update({"campeao": champ, "concluido": True})
    FLAG.write_text(json.dumps(aberto, indent=2), encoding="utf-8")
    print(f"Teste aberto e registrado em {FLAG.name}.")
