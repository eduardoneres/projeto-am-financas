"""Fase 4 (cont.): decomposição viés-variância, sensibilidade e curvas de aprendizado.

Usa só treino e validação. Lê os modelos ajustados em reports/models.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import learning_curve

from projeto.config import ROOT
from projeto.train import BOOSTING, ENSEMBLES, TAB, load_fitted, load_train_val

FIG = ROOT / "reports" / "figures"
BV_MODELS = ["logreg_l2", "cart", "bagging_cart", "random_forest", "xgboost", "lightgbm"]
ALIAS = {"learning_rate": "eta"}


def save_fig(fig, name: str):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150)
    plt.close(fig)


# ---------- decomposição viés-variância (perda quadrática sobre a probabilidade) ----------
def _boot_predict(model, X, y, Xv, seed):
    idx = np.random.default_rng(seed).integers(0, len(X), len(X))
    m = clone(model).fit(X.iloc[idx], y.iloc[idx])
    return m.predict_proba(Xv)[:, 1]


def bias_variance(model, Xtr, ytr, Xva, yva, n_boot=15, seed=0) -> dict:
    """Treina em n_boot reamostras bootstrap do treino e prediz na validação.

    Identidade exata:  Brier médio = E[(p̄ - y)^2] + E[Var_b(p)].
    O 1º termo é (viés² + ruído irredutível): com y observado, não se separam.
    """
    P = np.array(Parallel(n_jobs=-1)(
        delayed(_boot_predict)(model, Xtr, ytr, Xva, seed + b) for b in range(n_boot)))
    y, pbar = np.asarray(yva), P.mean(axis=0)
    return {"brier": float(((P - y) ** 2).mean()),
            "vies2_mais_ruido": float(((pbar - y) ** 2).mean()),
            "variancia": float(P.var(axis=0).mean())}


# ---------- sensibilidade a hiperparâmetros ----------
def sweep(est, param, values, Xtr, ytr, Xva, yva) -> pd.DataFrame:
    rows = []
    for v in values:
        m = clone(est).set_params(**{param: v}).fit(Xtr, ytr)
        rows.append({param: v, "auc_treino": roc_auc_score(ytr, m.predict_proba(Xtr)[:, 1]),
                     "auc_val": roc_auc_score(yva, m.predict_proba(Xva)[:, 1])})
    return pd.DataFrame(rows)


def plot_sweep(df, param, title, filename):

    fig, ax = plt.subplots(figsize=(8, 5))

    # Verifica se todos os valores podem ser interpretados como números
    x_numeric = pd.to_numeric(df[param], errors="coerce")

    if x_numeric.notna().all():

        # Parâmetro numérico
        order = x_numeric.argsort()

        plot_df = df.iloc[order]
        x = x_numeric.iloc[order]

        ax.plot(
            x,
            plot_df["auc_treino"],
            "o-",
            label="treino"
        )

        ax.plot(
            x,
            plot_df["auc_val"],
            "o-",
            label="validação"
        )

    else:

        # Parâmetro categórico ou com valores None
        labels = [
            "None" if pd.isna(v) else str(v)
            for v in df[param]
        ]

        x = list(range(len(df)))

        ax.plot(
            x,
            df["auc_treino"],
            "o-",
            label="treino"
        )

        ax.plot(
            x,
            df["auc_val"],
            "o-",
            label="validação"
        )

        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30)

    ax.set_title(title)
    ax.set_xlabel(param)
    ax.set_ylabel("ROC-AUC")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    output = ROOT / "reports" / "figures" / filename
    output.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)

def plot_learning_curves(ests: dict, Xtr, ytr, seed, cv, quick):
    fig, axs = plt.subplots(1, len(ests), figsize=(4.4 * len(ests), 3.6), squeeze=False)
    rows = []
    for ax, (name, est) in zip(axs[0], ests.items()):
        sizes, tr, va = learning_curve(
            est, Xtr, ytr, cv=cv, scoring="roc_auc", n_jobs=-1, shuffle=True,
            random_state=seed, train_sizes=np.linspace(0.2, 1.0, 3 if quick else 5))
        ax.plot(sizes, tr.mean(1), "o-", label="treino")
        ax.plot(sizes, va.mean(1), "s-", label="validação (CV)")
        ax.set(title=name, xlabel="tamanho do treino", ylabel="ROC-AUC")
        ax.legend()
        rows += [{"modelo": name, "n_treino": int(n), "auc_treino": a, "auc_cv": b}
                 for n, a, b in zip(sizes, tr.mean(1), va.mean(1))]
    save_fig(fig, "learning_curve.png")
    pd.DataFrame(rows).to_csv(TAB / "learning_curve.csv", index=False)


# ---------- checagem das hipóteses pré-registradas (docs/hipoteses.md) ----------
def check_hypotheses(val: pd.DataFrame, sweeps: dict) -> dict:
    auc = val["auc_val"]
    ens = [m for m in ENSEMBLES if m in auc.index]
    boost = [m for m in BOOSTING if m in auc.index]
    lin = [m for m in ("logreg_l2", "logreg_l1") if m in auc.index]
    out: dict = {"nota": "Valores na VALIDAÇÃO. 'refuta' indica que o critério de falseamento ocorreu."}
    if "random_forest" in auc.index and boost:
        d = float(auc["random_forest"] - auc[boost].max())
        out["criterio1_RF_supera_boosting_em_mais_de_0.01"] = {"diferenca_RF_menos_boosting": d, "refuta": bool(d > 0.01)}
    if ens and lin:
        d = float(auc[ens].max() - auc[lin].max())
        out["criterio2_nenhum_ensemble_supera_logistica_em_0.01"] = {"melhor_ensemble_menos_logistica": d, "refuta": bool(d <= 0.01)}
    xs, rs = sweeps.get("xgboost_n_estimators"), sweeps.get("random_forest_n_estimators")
    if xs is not None and rs is not None and len(xs) > 2 and len(rs) > 1:
        peak = int(np.argmax(xs["auc_val"].to_numpy()))
        drop = float(xs["auc_val"].max() - xs["auc_val"].iloc[-1])
        rf_up = bool(rs["auc_val"].iloc[-1] >= rs["auc_val"].iloc[-2])
        out["criterio3_boosting_pico_precoce_e_degrada"] = {
            "n_estimators_no_pico_xgb": xs.iloc[peak, 0], "queda_apos_pico": drop,
            "RF_continua_melhorando": rf_up, "refuta": bool(peak < len(xs) - 1 and drop > 0.005 and rf_up)}
    if "random_forest" in val.index and "cart" in val.index:
        g_rf, g_cart = float(val.loc["random_forest", "lacuna"]), float(val.loc["cart", "lacuna"])
        out["criterio4_gap_RF_nao_menor_que_CART"] = {"gap_RF": g_rf, "gap_CART": g_cart, "refuta": bool(g_rf >= g_cart)}
    # previsões numéricas registradas
    pred = {}
    if boost and lin:
        pred["boosting_vs_logistica (previsto 0,03-0,06)"] = float(auc[boost].max() - auc[lin].max())
    if boost and "random_forest" in auc.index:
        pred["boosting_vs_RF (previsto 0,01-0,03)"] = float(auc[boost].max() - auc["random_forest"])
    if "random_forest" in auc.index and "cart" in auc.index:
        pred["RF_vs_CART (previsto 0,03-0,06)"] = float(auc["random_forest"] - auc["cart"])
    out["previsoes_observadas_ganho_ROC_AUC"] = pred
    return out


def run_analysis(cfg: dict, quick: bool = False) -> None:
    seed = cfg["seed"]
    (Xtr, ytr), (Xva, yva) = load_train_val(cfg)
    fitted = load_fitted()
    val = pd.read_csv(TAB / "validacao.csv", index_col=0)
    champ = json.loads((TAB / "campeao.json").read_text())["campeao"]
    n_boot = 3 if quick else cfg.get("bv", {}).get("n_boot", 15)

    # 1) viés-variância
    bv = {}
    for name in BV_MODELS:
        if name in fitted:
            print(f"viés-variância: {name} ...", flush=True)
            bv[name] = bias_variance(fitted[name], Xtr, ytr, Xva, yva, n_boot, seed)
    bvdf = pd.DataFrame(bv).T.rename_axis("modelo")
    bvdf.to_csv(TAB / "vies_variancia.csv")
    print(bvdf.round(4))

    # 2) sensibilidade (profundidade, M, eta)
    q = quick
    specs = [("cart", "model__max_depth", [2, 5] if q else [1, 2, 3, 5, 8, 12, 20, None], "CART: profundidade"),
             ("random_forest", "model__n_estimators", [10, 30] if q else [10, 30, 100, 300, 600], "RF: nº de árvores M"),
             ("xgboost", "model__n_estimators", [25, 50] if q else [25, 100, 200, 400, 800], "XGBoost: nº de árvores M"),
             ("xgboost", "model__learning_rate", [0.1, 0.3] if q else [0.01, 0.03, 0.1, 0.3], "XGBoost: taxa η")]
    sweeps = {}
    for name, param, values, title in specs:
        if name not in fitted:
            continue
        key = param.split("__")[1]
        print(f"sensibilidade: {name} {key} ...", flush=True)
        df = sweep(fitted[name], param, values, Xtr, ytr, Xva, yva)
        short = ALIAS.get(key, key)
        df.to_csv(TAB / f"sweep_{name}_{short}.csv", index=False)
        plot_sweep(df, param, title, f"sweep_{name}_{short}.png")
        sweeps[f"{name}_{key}"] = df

    # 3) curvas de aprendizado
    lc = {m: fitted[m] for m in dict.fromkeys(["logreg_l2", "cart", champ]) if m in fitted}
    plot_learning_curves(lc, Xtr, ytr, seed, 2 if quick else 3, quick)

    # 4) checagem das hipóteses
    chk = check_hypotheses(val, sweeps)
    (TAB / "checagem_hipoteses.json").write_text(
        json.dumps(chk, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(chk, indent=2, ensure_ascii=False, default=str))
