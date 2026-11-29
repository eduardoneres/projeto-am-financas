import numpy as np
import pandas as pd

from projeto.eda import basic_inventory, check_dataset_gate, univariate_auc


def _toy_df(n: int = 1000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 8))
    y = (X[:, 0] + 0.5 * X[:, 1] + rng.normal(size=n) > 0).astype(int)
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(8)])
    df["ID"] = np.arange(n)
    df["target"] = y
    return df


def test_basic_inventory_excludes_id():
    df = _toy_df()
    inv = basic_inventory(df, "target", drop_cols=["ID"])
    assert inv["N"] == 1000
    assert inv["d"] == 8
    assert "ID" not in inv["features"]


def test_univariate_auc_perfect_separation():
    df = pd.DataFrame({"x": [0, 0, 1, 1], "target": [0, 0, 1, 1]})
    uni = univariate_auc(df, "target", ["x"], numeric_cols=["x"])
    assert uni.loc[0, "auc_abs"] == 1.0


def test_gate_passes_synthetic_dataset():
    df = _toy_df()
    report = check_dataset_gate(
        df.drop(columns=["ID", "target"]),
        df["target"],
        dataset_name="synthetic",
        verbose=False,
    )
    assert report["passed"] is True
    assert report["N"] == 1000
    assert report["d"] == 8


def test_gate_rejects_small_dataset():
    df = _toy_df(n=100)
    report = check_dataset_gate(
        df.drop(columns=["ID", "target"]),
        df["target"],
        dataset_name="synthetic",
        verbose=False,
    )
    assert report["passed"] is False
    assert any("Volume amostral" in failure for failure in report["failures"])
