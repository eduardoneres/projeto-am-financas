"""Carga, sanidade e particionamento dos dados (sem vazamento)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from projeto.config import ROOT

SPLIT_PATH = ROOT / "reports" / "tables" / "split_indices.json"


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


def _validate_split_indices(indices: dict[str, list[int]], n_rows: int) -> None:
    """Garante que os índices são posicionais, disjuntos e cobrem a base."""
    arrays: dict[str, np.ndarray] = {}
    for name, values in indices.items():
        arr = np.asarray(values)
        if arr.ndim != 1:
            raise ValueError(f"Índices de {name} devem ser unidimensionais.")
        if not np.issubdtype(arr.dtype, np.integer):
            raise ValueError(f"Índices de {name} devem ser inteiros.")
        if arr.size == 0:
            raise ValueError(f"Índices de {name} estão vazios.")
        if arr.min() < 0 or arr.max() >= n_rows:
            raise ValueError(f"Índices de {name} fora do intervalo [0, {n_rows}).")
        if np.unique(arr).size != arr.size:
            raise ValueError(f"Índices de {name} contêm duplicatas.")
        arrays[name] = arr

    union = np.concatenate(list(arrays.values()))
    if np.unique(union).size != union.size:
        raise ValueError("Os conjuntos de treino/validação/teste se sobrepõem.")
    if union.size != n_rows:
        raise ValueError(f"Os splits cobrem {union.size} linhas, mas a base tem {n_rows}.")


def load_splits(
    df: pd.DataFrame,
    cfg: dict,
    path: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Carrega o split salvo na Fase 1, preservando a ordem dos índices.

    Reutilizar os índices salvos garante que todas as fases seguintes trabalhem
    exatamente sobre as mesmas partições. O teste continua intocado: esta
    função apenas o separa.
    """
    path = Path(path) if path is not None else SPLIT_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Split não encontrado em {path}. Rode `uv run python src/run_eda.py`."
        )

    payload = json.loads(path.read_text(encoding="utf-8"))
    missing = [key for key in ("train", "val", "test") if key not in payload]
    if missing:
        raise ValueError(f"Chaves ausentes no arquivo de split: {missing}")

    indices = {key: list(payload[key]) for key in ("train", "val", "test")}
    _validate_split_indices(indices, len(df))
    for key, n_key in (("train", "n_train"), ("val", "n_val"), ("test", "n_test")):
        if n_key in payload and payload[n_key] != len(indices[key]):
            raise ValueError(
                f"{n_key}={payload[n_key]} não confere com {len(indices[key])} índices."
            )

    train = df.iloc[indices["train"]].copy()
    val = df.iloc[indices["val"]].copy()
    test = df.iloc[indices["test"]].copy()
    return train, val, test


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Intervalo de confiança de Wilson para uma proporção."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1.0 + z**2 / n
    center = (p + z**2 / (2.0 * n)) / denom
    half = z * np.sqrt(p * (1.0 - p) / n + z**2 / (4.0 * n**2)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def split_summary(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    target: str,
) -> pd.DataFrame:
    """Resumo por partição: N, positivos, taxa e IC95% de Wilson."""
    rows = []
    for name, part in (("train", train), ("val", val), ("test", test)):
        n = len(part)
        positives = int(part[target].sum())
        rate = positives / n if n else float("nan")
        low, high = wilson_ci(positives, n)
        rows.append(
            {
                "split": name,
                "n": n,
                "positives": positives,
                "negatives": n - positives,
                "positive_rate": rate,
                "ci_low": low,
                "ci_high": high,
            }
        )
    return pd.DataFrame(rows)
