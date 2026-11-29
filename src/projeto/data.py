"""Carga, sanidade e particionamento dos dados (sem vazamento)."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from projeto.config import ROOT


def load_raw(cfg: dict) -> pd.DataFrame:
    """Carrega o CSV; caminhos relativos são resolvidos a partir da raiz do projeto."""
    path = Path(cfg["data"]["raw_path"])
    if not path.is_absolute():
        path = ROOT / path
    return pd.read_csv(path)


def sanity_report(df: pd.DataFrame, target: str, drop_cols: list[str] | None = None) -> dict:
    """Checagens do 'gate de sanidade': N, d, faltantes, balanceamento do alvo."""
    drop_cols = drop_cols or []
    features = [c for c in df.columns if c != target and c not in drop_cols]
    n, d = df.shape[0], len(features)
    return {
        "N": n,
        "d": d,
        "n_cols": df.shape[1],
        "gate_N>=1000": n >= 1000,
        "gate_d>=8": d >= 8,
        "missing_total": int(df.isna().sum().sum()),
        "missing_frac": df.isna().mean().sort_values(ascending=False).head(10).to_dict(),
        "target_dist": df[target].value_counts(normalize=True).to_dict(),
        "target_counts": df[target].value_counts().to_dict(),
        "duplicados": int(df.duplicated().sum()),
        "colunas_constantes": [c for c in df.columns if df[c].nunique(dropna=False) <= 1],
    }


def split_data(df: pd.DataFrame, cfg: dict):
    """Retorna (train, val, test). Teste fica intocado até a avaliação final."""
    seed, sp, tgt = cfg["seed"], cfg["split"], cfg["data"]["target"]
    if sp["strategy"] == "temporal":
        df = df.sort_values(cfg["data"]["time_col"]).reset_index(drop=True)
        n = len(df)
        n_test = int(n * sp["test_size"])
        n_val = int(n * sp["val_size"])
        train = df.iloc[: n - n_test - n_val]
        val = df.iloc[n - n_test - n_val : n - n_test]
        test = df.iloc[n - n_test :]
        return train, val, test
    strat = df[tgt] if sp["strategy"] == "stratified" else None
    trainval, test = train_test_split(
        df, test_size=sp["test_size"], stratify=strat, random_state=seed
    )
    strat_tv = trainval[tgt] if strat is not None else None
    rel_val = sp["val_size"] / (1 - sp["test_size"])
    train, val = train_test_split(
        trainval, test_size=rel_val, stratify=strat_tv, random_state=seed
    )
    return train, val, test
