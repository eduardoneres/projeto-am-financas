"""Análise exploratória e gate de sanidade.

Os artefatos são salvos em `reports/tables/` e `reports/figures/`.
O conjunto de teste é separado, mas a EDA usa apenas o treino; o gate oficial
é uma auditoria de elegibilidade do dataset (não é a avaliação final).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch
from scipy import stats
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from projeto.config import ROOT
from projeto.data import load_raw, sanity_report, split_data

FIG_DIR = ROOT / "reports" / "figures"
TAB_DIR = ROOT / "reports" / "tables"

TOY_DATASETS_BLACKLIST = [
    "iris",
    "titanic",
    "boston",
    "boston_housing",
    "wine",
    "wine_quality",
    "breast_cancer",
    "cancer",
    "diabetes_simple",
]


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------
def _json_default(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def _write_json(payload: dict, path: Path) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=_json_default),
        encoding="utf-8",
    )


def _role(col: str, nominal: list[str], ordinal: list[str], numeric: list[str]) -> str:
    if col in nominal:
        return "nominal"
    if col in ordinal:
        return "ordinal"
    if col in numeric:
        return "numeric"
    return "outro"


def _wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _logit(p: float, eps: float = 1e-6) -> float:
    p = min(max(p, eps), 1 - eps)
    return float(np.log(p / (1 - p)))


# ---------------------------------------------------------------------------
# Gate de sanidade (adaptado do notebook de apoio do professor)
# ---------------------------------------------------------------------------
def check_dataset_gate(
    X: pd.DataFrame,
    y: pd.Series,
    dataset_name: str = "dataset",
    task_type: str = "classification",
    max_metric_threshold: float = 0.92,
    min_samples: int = 1000,
    min_features: int = 8,
    seed: int = 42,
    verbose: bool = True,
) -> dict:
    """Audita N, d, lista negra e não-trivialidade do baseline linear."""
    n = len(X)
    d = X.shape[1]
    failures: list[str] = []

    if n < min_samples:
        failures.append(
            f"Volume amostral insuficiente: N = {n:,} (mínimo exigido: {min_samples:,})."
        )
    if d < min_features:
        failures.append(
            f"Dimensionalidade insuficiente: d = {d} atributos (mínimo exigido: {min_features})."
        )

    normalized_name = dataset_name.lower().replace(" ", "_").replace("-", "_")
    for blacklisted in TOY_DATASETS_BLACKLIST:
        if blacklisted in normalized_name:
            failures.append(
                f"Base de brinquedo/clássica proibida identificada: '{dataset_name}'."
            )
            break

    metrics: dict[str, float | str] = {}
    if task_type == "classification":
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(C=1.0, max_iter=1000, random_state=seed)),
            ]
        )
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        cv_res = cross_validate(
            pipe,
            X,
            y,
            cv=cv,
            scoring=["accuracy", "f1_weighted", "roc_auc"],
        )
        acc = float(np.mean(cv_res["test_accuracy"]))
        f1 = float(np.mean(cv_res["test_f1_weighted"]))
        auc = float(np.mean(cv_res["test_roc_auc"]))
        max_metric = max(acc, f1, auc)
        if max_metric == auc:
            metric_name = "ROC-AUC"
        elif max_metric == f1:
            metric_name = "F1 ponderado"
        else:
            metric_name = "Acurácia"

        metrics = {
            "accuracy": acc,
            "f1_weighted": f1,
            "roc_auc": auc,
            "max_metric": max_metric,
            "metric_name": metric_name,
        }
        if max_metric > max_metric_threshold:
            failures.append(
                f"Problema estatisticamente trivial: baseline linear atingiu "
                f"{metric_name} = {max_metric:.3f} (limite máximo: {max_metric_threshold:.2f})."
            )
    else:
        from sklearn.linear_model import Ridge

        pipe = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))])
        cv_res = cross_validate(pipe, X, y, cv=5, scoring=["r2"])
        r2 = float(np.mean(cv_res["test_r2"]))
        metrics = {"r2": r2, "max_metric": r2, "metric_name": "R²"}
        if r2 > max_metric_threshold:
            failures.append(
                f"Problema trivial: baseline linear atingiu R² = {r2:.3f} "
                f"(limite máximo: {max_metric_threshold:.2f})."
            )

    passed = len(failures) == 0
    report = {
        "dataset": dataset_name,
        "task_type": task_type,
        "passed": passed,
        "N": n,
        "d": d,
        "failures": failures,
        **metrics,
    }

    if verbose:
        print("=" * 72)
        print(f"RELATÓRIO DE AUDITORIA - GATE DE SANIDADE: {dataset_name}")
        print("=" * 72)
        print(f"- Dimensões observadas : N = {n:,} amostras, d = {d} atributos")
        if task_type == "classification":
            print(
                f"- Desempenho baseline  : Acurácia = {metrics['accuracy']:.3f} | "
                f"F1 = {metrics['f1_weighted']:.3f} | ROC-AUC = {metrics['roc_auc']:.3f}"
            )
        else:
            print(f"- Desempenho baseline  : R² = {metrics['r2']:.3f}")
        print("-" * 72)
        if passed:
            print("APROVADO NO GATE DE SANIDADE!")
            print("O conjunto de dados é elegível para o Projeto Final.")
        else:
            print("REPROVADO NO GATE DE SANIDADE!")
            for idx, fail in enumerate(failures, 1):
                print(f"  {idx}. [FALHA] {fail}")
        print("=" * 72)

    return report


# ---------------------------------------------------------------------------
# Inventário e estatísticas descritivas
# ---------------------------------------------------------------------------
def basic_inventory(
    df: pd.DataFrame,
    target: str,
    drop_cols: list[str] | None = None,
    nominal_cols: list[str] | None = None,
    ordinal_cols: list[str] | None = None,
    numeric_cols: list[str] | None = None,
) -> dict:
    drop_cols = list(drop_cols or [])
    nominal_cols = list(nominal_cols or [])
    ordinal_cols = list(ordinal_cols or [])
    numeric_cols = list(numeric_cols or [])

    base = sanity_report(df, target, drop_cols)
    features = [c for c in df.columns if c != target and c not in drop_cols]
    base.update(
        {
            "features": features,
            "roles": {
                c: _role(c, nominal_cols, ordinal_cols, numeric_cols) for c in features
            },
            "dtypes": {c: str(df[c].dtype) for c in df.columns},
        }
    )
    return base


def variable_summary(
    df: pd.DataFrame,
    target: str,
    drop_cols: list[str] | None = None,
    nominal_cols: list[str] | None = None,
    ordinal_cols: list[str] | None = None,
    numeric_cols: list[str] | None = None,
) -> pd.DataFrame:
    drop_cols = list(drop_cols or [])
    nominal_cols = list(nominal_cols or [])
    ordinal_cols = list(ordinal_cols or [])
    numeric_cols = list(numeric_cols or [])
    features = [c for c in df.columns if c != target and c not in drop_cols]

    rows = []
    for col in features:
        s = df[col]
        role = _role(col, nominal_cols, ordinal_cols, numeric_cols)
        row = {
            "variable": col,
            "role": role,
            "dtype": str(s.dtype),
            "n_missing": int(s.isna().sum()),
            "n_unique": int(s.nunique(dropna=False)),
        }
        if role in {"numeric", "ordinal"}:
            clean = s.dropna()
            row.update(
                {
                    "min": float(clean.min()) if len(clean) else np.nan,
                    "max": float(clean.max()) if len(clean) else np.nan,
                    "mean": float(clean.mean()) if len(clean) else np.nan,
                    "median": float(clean.median()) if len(clean) else np.nan,
                    "std": float(clean.std()) if len(clean) > 1 else np.nan,
                    "skew": float(stats.skew(clean)) if len(clean) > 2 else np.nan,
                    "kurtosis": float(stats.kurtosis(clean)) if len(clean) > 3 else np.nan,
                    "n_negative": int((clean < 0).sum()),
                    "n_zero": int((clean == 0).sum()),
                }
            )
        else:
            row.update(
                {
                    "min": np.nan,
                    "max": np.nan,
                    "mean": np.nan,
                    "median": np.nan,
                    "std": np.nan,
                    "skew": np.nan,
                    "kurtosis": np.nan,
                    "n_negative": np.nan,
                    "n_zero": np.nan,
                }
            )

        if role in {"nominal", "ordinal"}:
            top = s.value_counts(dropna=False).head(5)
            row["top_values"] = "; ".join(f"{k}: {v}" for k, v in top.items())
        else:
            row["top_values"] = ""
        rows.append(row)

    return pd.DataFrame(rows)


def univariate_auc(
    df: pd.DataFrame,
    target: str,
    features: list[str],
    nominal_cols: list[str] | None = None,
    ordinal_cols: list[str] | None = None,
    numeric_cols: list[str] | None = None,
) -> pd.DataFrame:
    """AUC univariada. Para nominais, avalia cada nível (one-hot) e guarda o máximo."""
    nominal_cols = list(nominal_cols or [])
    ordinal_cols = list(ordinal_cols or [])
    numeric_cols = list(numeric_cols or [])
    y = df[target].astype(int)
    rows = []

    for col in features:
        role = _role(col, nominal_cols, ordinal_cols, numeric_cols)
        if role == "nominal":
            dummies = pd.get_dummies(df[col], prefix=col)
            for dummy in dummies.columns:
                x = dummies[dummy]
                if x.nunique() < 2:
                    continue
                auc = float(roc_auc_score(y, x))
                level = dummy.split("_", 1)[-1] if "_" in dummy else dummy
                rows.append(
                    {
                        "feature": col,
                        "label": f"{col}={level}",
                        "role": role,
                        "level": level,
                        "auc": auc,
                        "auc_abs": max(auc, 1 - auc),
                        "direction": "positiva" if auc >= 0.5 else "negativa",
                    }
                )
        else:
            x = df[col]
            if x.nunique() < 2:
                continue
            auc = float(roc_auc_score(y, x))
            rows.append(
                {
                    "feature": col,
                    "label": col,
                    "role": role,
                    "level": "",
                    "auc": auc,
                    "auc_abs": max(auc, 1 - auc),
                    "direction": "positiva" if auc >= 0.5 else "negativa",
                }
            )

    return (
        pd.DataFrame(rows)
        .sort_values("auc_abs", ascending=False)
        .reset_index(drop=True)
    )


def correlation_tables(
    df: pd.DataFrame, features: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    pearson = df[features].corr(method="pearson")
    spearman = df[features].corr(method="spearman")
    return pearson, spearman


def vif_table(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """VIF calculado manualmente (1 / (1 - R²)) para evitar dependência extra."""
    rows = []
    data = df[features].astype(float)
    for col in features:
        if data[col].nunique() < 2:
            continue
        others = [c for c in features if c != col]
        if not others:
            continue
        model = LinearRegression()
        model.fit(data[others], data[col])
        r2 = float(model.score(data[others], data[col]))
        vif = 1 / (1 - r2) if r2 < 1 else np.inf
        rows.append(
            {
                "variable": col,
                "r2": r2,
                "vif": float(min(vif, 1e6)),
            }
        )
    return pd.DataFrame(rows).sort_values("vif", ascending=False).reset_index(drop=True)


def target_rate_by_level(
    df: pd.DataFrame, target: str, cat_cols: list[str]
) -> pd.DataFrame:
    rows = []
    for col in cat_cols:
        for level, group in df.groupby(col, dropna=False):
            n = len(group)
            k = int(group[target].sum())
            lo, hi = _wilson_ci(k, n)
            rows.append(
                {
                    "feature": col,
                    "level": level,
                    "n": n,
                    "n_default": k,
                    "rate": k / n if n else np.nan,
                    "ci_low": lo,
                    "ci_high": hi,
                }
            )
    return pd.DataFrame(rows)


def logit_by_decile(
    df: pd.DataFrame, target: str, features: list[str], n_bins: int = 10
) -> pd.DataFrame:
    """Log-odds do alvo por decil, com IC95% (Wilson transformado)."""
    rows = []
    for col in features:
        s = df[col]
        if s.nunique() < 2:
            continue
        try:
            bins = pd.qcut(s, q=n_bins, duplicates="drop")
        except ValueError:
            continue
        for interval, group in df.groupby(bins, observed=True):
            n = len(group)
            k = int(group[target].sum())
            rate_raw = k / n if n else np.nan
            rate_smooth = (k + 0.5) / (n + 1)
            lo, hi = _wilson_ci(k, n)
            rows.append(
                {
                    "feature": col,
                    "bin": str(interval),
                    "bin_left": float(interval.left),
                    "bin_right": float(interval.right),
                    "n": n,
                    "n_default": k,
                    "rate": rate_raw,
                    "log_odds": float(np.log(rate_smooth / (1 - rate_smooth))),
                    "ci_low": _logit(lo),
                    "ci_high": _logit(hi),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------
def plot_target_distribution(df: pd.DataFrame, target: str, path: Path) -> None:
    counts = df[target].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(counts.index.astype(str), counts.values, color=["#4C72B0", "#C44E52"])
    ax.set_title("Distribuição da variável alvo")
    ax.set_xlabel(target)
    ax.set_ylabel("Contagem")
    ax.set_ylim(0, counts.max() * 1.18)
    for bar, value in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value,
            f"{value:,}\n({value / len(df):.2%})",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_correlation_heatmap(corr: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 10))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr,
        mask=mask,
        cmap="vlag",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Correlação de Pearson (atributos numéricos e ordinais)")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
    plt.setp(ax.get_yticklabels(), fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_univariate_auc(uni: pd.DataFrame, path: Path, top_n: int = 15) -> None:
    top = uni.head(top_n).iloc[::-1].copy()
    colors = {"numeric": "#4C72B0", "ordinal": "#DD8452", "nominal": "#55A868"}
    bar_colors = top["role"].map(colors).fillna("#888888")

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top["label"], top["auc_abs"], color=bar_colors)
    ax.axvline(0.5, color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("AUC univariada (|AUC - 0,5| + 0,5)")
    ax.set_title(f"Top {len(top)} atributos por AUC univariada")
    ax.set_xlim(0.45, max(0.8, float(top["auc_abs"].max()) + 0.05))
    for y, value in enumerate(top["auc_abs"]):
        ax.text(value + 0.003, y, f"{value:.3f}", va="center", fontsize=8)

    present = [role for role in colors if role in top["role"].unique()]
    handles = [Patch(color=colors[role], label=role) for role in present]
    if handles:
        ax.legend(handles=handles, loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_logit_by_decile(logit_df: pd.DataFrame, features: list[str], path: Path) -> None:
    if not features:
        return
    fig, axes = plt.subplots(1, len(features), figsize=(5 * len(features), 4), squeeze=False)
    for ax, col in zip(axes[0], features):
        sub = logit_df[logit_df["feature"] == col].sort_values("bin_left")
        if sub.empty:
            ax.axis("off")
            continue
        x = np.arange(len(sub))
        lower = np.maximum(0, sub["log_odds"] - sub["ci_low"])
        upper = np.maximum(0, sub["ci_high"] - sub["log_odds"])
        ax.errorbar(
            x,
            sub["log_odds"],
            yerr=[lower, upper],
            fmt="o-",
            capsize=3,
            color="#4C72B0",
        )
        ax.set_xticks(x)
        ax.set_xticklabels(sub["bin"], rotation=45, ha="right", fontsize=8)
        ax.set_title(col)
        ax.set_ylabel("log-odds")
        ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    fig.suptitle("Log-odds do alvo por decil (checagem de linearidade no logit)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_target_rate_by_category(
    rates: pd.DataFrame, features: list[str], path: Path, overall_rate: float
) -> None:
    ncols = 2
    nrows = int(np.ceil(len(features) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(10, 4 * nrows), squeeze=False)
    for ax, col in zip(axes.ravel(), features):
        sub = rates[rates["feature"] == col].copy()
        if sub.empty:
            ax.axis("off")
            continue
        sub["level_str"] = sub["level"].astype(str)
        x = np.arange(len(sub))
        lower = np.maximum(0, sub["rate"] - sub["ci_low"])
        upper = np.maximum(0, sub["ci_high"] - sub["rate"])
        ax.errorbar(x, sub["rate"], yerr=[lower, upper], fmt="o", capsize=3, color="#C44E52")
        ax.set_xticks(x)
        ax.set_xticklabels(sub["level_str"], rotation=45, ha="right")
        ax.set_title(col)
        ax.set_ylabel("Taxa de inadimplência")
        ax.set_ylim(0, max(0.6, float(sub["ci_high"].max()) * 1.1))
        ax.axhline(overall_rate, color="gray", linestyle="--", linewidth=0.8)
    for ax in axes.ravel()[len(features) :]:
        ax.axis("off")
    fig.suptitle("Taxa de inadimplência por categoria (IC95% Wilson)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_distributions_by_class(
    df: pd.DataFrame, target: str, features: list[str], path: Path
) -> None:
    ncols = 2
    nrows = int(np.ceil(len(features) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(10, 4 * nrows), squeeze=False)
    for ax, col in zip(axes.ravel(), features):
        sns.boxplot(data=df, x=target, y=col, ax=ax, showfliers=False, color="#4C72B0")
        ax.set_title(col)
        ax.set_xlabel("Inadimplente (0 = não, 1 = sim)")
        ax.set_ylabel(col)
    for ax in axes.ravel()[len(features) :]:
        ax.axis("off")
    fig.suptitle("Distribuição dos atributos por classe (sem outliers extremos)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Resumo e orquestração
# ---------------------------------------------------------------------------
def _top_corr_pairs(corr: pd.DataFrame, top_n: int = 10) -> list[dict]:
    pairs = []
    cols = list(corr.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            pairs.append(
                {"a": cols[i], "b": cols[j], "rho": float(corr.iloc[i, j])}
            )
    pairs.sort(key=lambda item: abs(item["rho"]), reverse=True)
    return pairs[:top_n]


def _summary_markdown(
    inv: dict,
    gate: dict,
    uni: pd.DataFrame,
    vif: pd.DataFrame,
    corr: pd.DataFrame,
    rates: pd.DataFrame,
) -> str:
    lines = ["# Resumo da EDA e do gate de sanidade", ""]
    lines.append(f"- **N:** {inv['N']:,}")
    lines.append(f"- **d informativo:** {inv['d']}")
    lines.append(f"- **Faltantes:** {inv['missing_total']}")
    lines.append(f"- **Duplicatas:** {inv['duplicados']}")
    lines.append(f"- **Distribuição do alvo:** {inv['target_counts']}")
    lines.append("")

    lines.append("## Gate de sanidade")
    lines.append(f"- **Resultado:** {'APROVADO' if gate['passed'] else 'REPROVADO'}")
    if gate.get("metric_name"):
        lines.append(
            f"- Acurácia: {gate['accuracy']:.4f} | F1 ponderado: {gate['f1_weighted']:.4f} | "
            f"ROC-AUC: {gate['roc_auc']:.4f}"
        )
        lines.append(
            f"- Métrica máxima: {gate['max_metric']:.4f} ({gate['metric_name']})"
        )
    if gate.get("failures"):
        lines.append("- Falhas: " + "; ".join(gate["failures"]))
    lines.append("")

    lines.append("## Top 10 atributos por AUC univariada")
    for _, row in uni.head(10).iterrows():
        lines.append(
            f"- `{row['label']}`: {row['auc_abs']:.4f} ({row['direction']})"
        )
    lines.append("")

    lines.append("## Top 10 VIF")
    for _, row in vif.head(10).iterrows():
        lines.append(f"- `{row['variable']}`: {row['vif']:.2f}")
    lines.append("")

    lines.append("## Top 10 correlações (Pearson)")
    for pair in _top_corr_pairs(corr, 10):
        lines.append(f"- `{pair['a']}` x `{pair['b']}`: {pair['rho']:.3f}")
    lines.append("")

    lines.append("## Taxa de inadimplência por categoria")
    for col in ["SEX", "EDUCATION", "MARRIAGE", "PAY_0"]:
        sub = rates[rates["feature"] == col]
        if sub.empty:
            continue
        lines.append(f"### {col}")
        for _, row in sub.iterrows():
            lines.append(
                f"- {row['level']}: {row['rate']:.2%} "
                f"(n={row['n']}, IC95% [{row['ci_low']:.2%}, {row['ci_high']:.2%}])"
            )
    lines.append("")

    lines.append("## Decisões de dados (a confirmar)")
    lines.append("- Excluir `ID` das features.")
    lines.append(
        "- Agrupar níveis raros/indocumentados de `EDUCATION` (0, 5, 6) e `MARRIAGE` (0)."
    )
    lines.append("- Manter `PAY_*` como ordinal; documentar os códigos -2 e 0.")
    lines.append("- Não remover outliers automaticamente; avaliar no contexto de crédito.")
    lines.append(
        "- Sem coluna temporal: split estratificado, com limitação documentada no relatório."
    )
    lines.append("")
    return "\n".join(lines)


def run_eda(cfg: dict, verbose: bool = True) -> dict:
    """Executa a Fase 1 e salva tabelas, figuras e resumo."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)

    df = load_raw(cfg)
    data_cfg = cfg["data"]
    target = data_cfg["target"]
    drop_cols = data_cfg.get("drop_cols", [])
    nominal_cols = data_cfg.get("nominal_cols", [])
    ordinal_cols = data_cfg.get("ordinal_cols", [])
    numeric_cols = data_cfg.get("numeric_cols", [])
    features = [c for c in df.columns if c != target and c not in drop_cols]

    inv = basic_inventory(
        df, target, drop_cols, nominal_cols, ordinal_cols, numeric_cols
    )
    _write_json(inv, TAB_DIR / "sanity.json")

    train, val, test = split_data(df, cfg)
    split_payload = {
        "train": train.index.tolist(),
        "val": val.index.tolist(),
        "test": test.index.tolist(),
        "n_train": len(train),
        "n_val": len(val),
        "n_test": len(test),
    }
    _write_json(split_payload, TAB_DIR / "split_indices.json")

    gate = check_dataset_gate(
        df[features],
        df[target],
        dataset_name="Default of Credit Card Clients (UCI 350)",
        task_type="classification",
        max_metric_threshold=0.92,
        min_samples=1000,
        min_features=8,
        seed=cfg["seed"],
        verbose=verbose,
    )
    _write_json(gate, TAB_DIR / "gate_report.json")

    var_summary = variable_summary(
        train, target, drop_cols, nominal_cols, ordinal_cols, numeric_cols
    )
    var_summary.to_csv(TAB_DIR / "variable_summary.csv", index=False)

    uni = univariate_auc(
        train, target, features, nominal_cols, ordinal_cols, numeric_cols
    )
    uni.to_csv(TAB_DIR / "univariate_auc.csv", index=False)

    corr_features = numeric_cols + ordinal_cols
    pearson, spearman = correlation_tables(train, corr_features)
    pearson.to_csv(TAB_DIR / "correlation_pearson.csv")
    spearman.to_csv(TAB_DIR / "correlation_spearman.csv")

    vif = vif_table(train, corr_features)
    vif.to_csv(TAB_DIR / "vif.csv", index=False)

    rates = target_rate_by_level(train, target, nominal_cols + ordinal_cols)
    rates.to_csv(TAB_DIR / "target_rate_by_level.csv", index=False)

    top_numeric = (
        uni[(uni["role"] == "numeric") & uni["auc_abs"].notna()]
        .head(3)["feature"]
        .tolist()
    )
    logit_df = logit_by_decile(train, target, top_numeric)
    logit_df.to_csv(TAB_DIR / "logit_by_decile.csv", index=False)

    figures: dict[str, Path] = {}
    figures["target_distribution"] = FIG_DIR / "target_distribution.png"
    plot_target_distribution(df, target, figures["target_distribution"])

    figures["correlation_heatmap"] = FIG_DIR / "correlation_heatmap.png"
    plot_correlation_heatmap(pearson, figures["correlation_heatmap"])

    figures["univariate_auc"] = FIG_DIR / "univariate_auc.png"
    plot_univariate_auc(uni, figures["univariate_auc"])

    if top_numeric:
        figures["logit_by_decile"] = FIG_DIR / "logit_by_decile.png"
        plot_logit_by_decile(logit_df, top_numeric, figures["logit_by_decile"])

    figures["target_rate_by_category"] = FIG_DIR / "target_rate_by_category.png"
    plot_target_rate_by_category(
        rates,
        ["SEX", "EDUCATION", "MARRIAGE", "PAY_0"],
        figures["target_rate_by_category"],
        overall_rate=float(train[target].mean()),
    )

    figures["distributions_by_class"] = FIG_DIR / "distributions_by_class.png"
    plot_distributions_by_class(
        train,
        target,
        ["LIMIT_BAL", "AGE", "BILL_AMT1", "PAY_AMT1"],
        figures["distributions_by_class"],
    )

    summary_md = _summary_markdown(inv, gate, uni, vif, pearson, rates)
    (TAB_DIR / "eda_summary.md").write_text(summary_md, encoding="utf-8")

    summary = {
        "N": inv["N"],
        "d": inv["d"],
        "target": target,
        "target_counts": inv["target_counts"],
        "missing_total": inv["missing_total"],
        "duplicados": inv["duplicados"],
        "gate_passed": gate["passed"],
        "gate_metrics": {
            key: gate[key]
            for key in ("accuracy", "f1_weighted", "roc_auc", "max_metric", "metric_name")
            if key in gate
        },
        "top_univariate_auc": uni.head(10)[
            ["label", "auc_abs", "direction"]
        ].to_dict(orient="records"),
        "top_vif": vif.head(10)[["variable", "vif"]].to_dict(orient="records"),
        "top_correlations": _top_corr_pairs(pearson, 10),
        "split_sizes": {
            "train": len(train),
            "val": len(val),
            "test": len(test),
        },
    }
    _write_json(summary, TAB_DIR / "eda_summary.json")

    if verbose:
        print()
        print(f"Artefatos salvos em {TAB_DIR} e {FIG_DIR}")
        print(f"Resumo: {TAB_DIR / 'eda_summary.md'}")

    return {
        "inventory": inv,
        "gate": gate,
        "summary": summary,
        "tables": {
            "sanity": TAB_DIR / "sanity.json",
            "gate_report": TAB_DIR / "gate_report.json",
            "split_indices": TAB_DIR / "split_indices.json",
            "variable_summary": TAB_DIR / "variable_summary.csv",
            "univariate_auc": TAB_DIR / "univariate_auc.csv",
            "correlation_pearson": TAB_DIR / "correlation_pearson.csv",
            "correlation_spearman": TAB_DIR / "correlation_spearman.csv",
            "vif": TAB_DIR / "vif.csv",
            "target_rate_by_level": TAB_DIR / "target_rate_by_level.csv",
            "logit_by_decile": TAB_DIR / "logit_by_decile.csv",
            "eda_summary_md": TAB_DIR / "eda_summary.md",
            "eda_summary_json": TAB_DIR / "eda_summary.json",
        },
        "figures": {name: path for name, path in figures.items()},
    }
