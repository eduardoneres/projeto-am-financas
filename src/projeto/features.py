"""Codificação e pré-processamento dos atributos.

Regras:
- O agrupamento de níveis raros é uma decisão fixa de domínio (Fase 1) e não
  aprende nada dos dados; por isso pode ser aplicado antes do split.
- Imputação, escala e one-hot são aprendidas e ficam dentro do ``Pipeline``,
  ajustado apenas no treino.
"""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RARE_LABEL = "outros"

# Níveis raros/indocumentados agrupados em "outros" (decisão da Fase 1).
RARE_LEVELS: dict[str, dict[int, str]] = {
    "EDUCATION": {0: RARE_LABEL, 4: RARE_LABEL, 5: RARE_LABEL, 6: RARE_LABEL},
    "MARRIAGE": {0: RARE_LABEL},
}


def group_rare_levels(
    df: pd.DataFrame,
    mapping: dict[str, dict[int, str]] | None = None,
) -> pd.DataFrame:
    """Substitui níveis raros por uma categoria única ``outros``.

    A regra é fixa (definida na EDA) e não depende de estatísticas do split,
    portanto não introduz vazamento. A função não altera o dataframe original.
    """
    mapping = RARE_LEVELS if mapping is None else mapping
    out = df.copy()
    for col, levels in mapping.items():
        if col not in out.columns:
            raise KeyError(f"Coluna nominal ausente para agrupamento: {col}")
        out[col] = out[col].replace(levels)
    return out


def feature_columns(cfg: dict) -> list[str]:
    """Atributos informativos, na ordem numérica -> ordinal -> nominal."""
    data = cfg["data"]
    drop = set(data.get("drop_cols", []))
    target = data["target"]
    cols = list(data["numeric_cols"]) + list(data["ordinal_cols"]) + list(data["nominal_cols"])
    return [col for col in cols if col not in drop and col != target]


def split_xy(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.Series]:
    """Separa ``X`` e ``y`` usando apenas as colunas declaradas no config.

    As nominais são convertidas para ``str`` para que o one-hot tenha
    categorias homogêneas, inclusive depois do agrupamento de níveis raros.
    """
    data = cfg["data"]
    target = data["target"]
    cols = feature_columns(cfg)
    missing = [col for col in cols if col not in df.columns]
    if missing:
        raise KeyError(f"Colunas ausentes no dataframe: {missing}")

    X = df.loc[:, cols].copy()
    nominal = [col for col in data["nominal_cols"] if col in X.columns]
    if nominal:
        X[nominal] = X[nominal].astype(str)
    y = df[target].astype(int).copy()
    return X, y


def _numeric_pipeline(scale: bool) -> Pipeline:
    steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    return Pipeline(steps)


def _nominal_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=float),
            ),
        ]
    )


def build_preprocessor(cfg: dict, scale: bool = True) -> ColumnTransformer:
    """``ColumnTransformer`` que deve ser ajustado apenas no treino.

    ``scale=True`` para modelos sensíveis à escala (logística e SVM);
    ``scale=False`` para árvores, que não precisam de padronização.
    """
    data = cfg["data"]
    transformers = [
        ("num", _numeric_pipeline(scale), list(data["numeric_cols"])),
        ("ord", _numeric_pipeline(scale), list(data["ordinal_cols"])),
        ("nom", _nominal_pipeline(), list(data["nominal_cols"])),
    ]
    pre = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=True)
    pre.set_output(transform="pandas")
    return pre
