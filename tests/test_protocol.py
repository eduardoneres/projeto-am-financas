"""Testes do protocolo experimental e das garantias anti-vazamento."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from projeto.config import load_config
from projeto.data import load_raw, load_splits, split_data, split_summary
from projeto.features import (
    RARE_LABEL,
    build_preprocessor,
    feature_columns,
    group_rare_levels,
    split_xy,
)
from projeto.models import PARAM_SPACES, SEARCH_ITER, build_models
from projeto.protocol import audit_leakage, make_cv, make_search


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def _toy_df(n: int = 600, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = load_config()["data"]
    df = pd.DataFrame(index=pd.RangeIndex(n))
    df["ID"] = np.arange(n)
    for col in data["numeric_cols"]:
        df[col] = rng.normal(loc=1000.0, scale=100.0, size=n)
    for col in data["ordinal_cols"]:
        df[col] = rng.integers(-2, 4, size=n)
    for col in data["nominal_cols"]:
        df[col] = rng.integers(1, 4, size=n)
    df[data["target"]] = rng.integers(0, 2, size=n)
    return df


def _split_payload(train, val, test) -> dict:
    return {
        "train": train.index.tolist(),
        "val": val.index.tolist(),
        "test": test.index.tolist(),
        "n_train": len(train),
        "n_val": len(val),
        "n_test": len(test),
    }


def _write_payload(path, payload: dict) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_split_data_indices_disjoint_and_complete(cfg, tmp_path):
    df = _toy_df()
    train, val, test = split_data(df, cfg)
    payload = _split_payload(train, val, test)
    path = tmp_path / "split.json"
    _write_payload(path, payload)

    tr, va, te = load_splits(df, cfg, path=path)

    assert tr.index.tolist() == payload["train"]
    assert va.index.tolist() == payload["val"]
    assert te.index.tolist() == payload["test"]
    assert len(tr) + len(va) + len(te) == len(df)
    assert set(tr.index).isdisjoint(va.index)
    assert set(tr.index).isdisjoint(te.index)
    assert set(va.index).isdisjoint(te.index)


def test_load_splits_preserves_order(cfg, tmp_path):
    df = _toy_df(10)
    path = tmp_path / "split.json"
    _write_payload(
        path,
        {"train": [3, 1, 2], "val": [0, 4], "test": [5, 6, 7, 8, 9]},
    )

    tr, va, te = load_splits(df, cfg, path=path)

    assert tr.index.tolist() == [3, 1, 2]
    assert va.index.tolist() == [0, 4]
    assert te.index.tolist() == [5, 6, 7, 8, 9]


def test_load_splits_rejects_overlap(cfg, tmp_path):
    df = _toy_df(30)
    train, val, test = split_data(df, cfg)
    payload = _split_payload(train, val, test)
    payload["val"].append(payload["train"][0])
    path = tmp_path / "split.json"
    _write_payload(path, payload)

    with pytest.raises(ValueError, match="sobrepõem"):
        load_splits(df, cfg, path=path)


def test_load_splits_rejects_incomplete(cfg, tmp_path):
    df = _toy_df(30)
    train, val, test = split_data(df, cfg)
    payload = _split_payload(train, val, test)
    payload["test"].pop()
    path = tmp_path / "split.json"
    _write_payload(path, payload)

    with pytest.raises(ValueError, match="cobrem"):
        load_splits(df, cfg, path=path)


def test_split_summary_totals(cfg):
    df = _toy_df()
    train, val, test = split_data(df, cfg)
    summary = split_summary(train, val, test, cfg["data"]["target"])

    assert list(summary["split"]) == ["train", "val", "test"]
    assert summary["n"].sum() == len(df)
    assert summary["positives"].sum() == int(df[cfg["data"]["target"]].sum())
    assert (summary["ci_low"] <= summary["positive_rate"]).all()
    assert (summary["positive_rate"] <= summary["ci_high"]).all()


def test_features_exclude_id_and_target(cfg):
    df = _toy_df()
    X, y = split_xy(df, cfg)

    assert len(X.columns) == 23
    assert "ID" not in X.columns
    assert cfg["data"]["target"] not in X.columns
    assert list(X.columns) == feature_columns(cfg)
    assert y.name == cfg["data"]["target"]


def test_rare_levels_grouped():
    df = _toy_df(20)
    df.loc[0, "EDUCATION"] = 0
    df.loc[1, "EDUCATION"] = 4
    df.loc[2, "EDUCATION"] = 5
    df.loc[3, "EDUCATION"] = 6
    df.loc[4, "MARRIAGE"] = 0

    grouped = group_rare_levels(df)

    assert grouped.loc[0:3, "EDUCATION"].tolist() == [RARE_LABEL] * 4
    assert grouped.loc[4, "MARRIAGE"] == RARE_LABEL
    assert grouped.loc[5, "EDUCATION"] == df.loc[5, "EDUCATION"]


def test_preprocessor_fit_on_train_only(cfg):
    df = _toy_df(600)
    train, val, _ = split_data(df, cfg)
    Xtr, ytr = split_xy(train, cfg)
    Xva, _ = split_xy(val, cfg)

    pre = build_preprocessor(cfg, scale=True).fit(Xtr, ytr)
    scaler = pre.named_transformers_["num"].named_steps["scaler"]
    numeric = cfg["data"]["numeric_cols"]

    np.testing.assert_allclose(
        scaler.mean_, Xtr[numeric].mean().to_numpy(dtype=float), rtol=1e-12
    )
    full_mean = pd.concat([Xtr, Xva])[numeric].mean().to_numpy(dtype=float)
    assert not np.allclose(scaler.mean_, full_mean)


def test_onehot_categories_from_train_only(cfg):
    df = _toy_df(200)
    train = df.iloc[:150].copy()
    val = df.iloc[150:].copy()
    train["SEX"] = 1
    val["SEX"] = 2

    Xtr, ytr = split_xy(train, cfg)
    Xva, _ = split_xy(val, cfg)
    pre = build_preprocessor(cfg, scale=False).fit(Xtr, ytr)
    onehot = pre.named_transformers_["nom"].named_steps["onehot"]
    sex_idx = cfg["data"]["nominal_cols"].index("SEX")

    assert list(onehot.categories_[sex_idx]) == ["1"]
    Zva = pre.transform(Xva)
    sex_cols = [col for col in Zva.columns if col.startswith("nom__SEX_")]
    assert sex_cols
    assert (Zva[sex_cols].to_numpy() == 0).all()


def test_transform_has_no_nan(cfg):
    df = _toy_df(300)
    train, val, _ = split_data(df, cfg)
    Xtr, ytr = split_xy(train, cfg)
    Xva, _ = split_xy(val, cfg)
    pre = build_preprocessor(cfg, scale=True).fit(Xtr, ytr)

    for transformed in (pre.transform(Xtr), pre.transform(Xva)):
        assert np.isfinite(transformed.to_numpy()).all()


def test_cv_folds_within_train_and_stratified(cfg):
    df = _toy_df(600)
    train, _, _ = split_data(df, cfg)
    X, y = split_xy(train, cfg)
    cv = make_cv(cfg)
    overall = y.mean()

    for train_idx, val_idx in cv.split(X, y):
        assert set(train_idx).isdisjoint(val_idx)
        assert set(train_idx) | set(val_idx) == set(range(len(X)))
        assert abs(y.iloc[val_idx].mean() - overall) < 0.08


def test_cv_reproducible(cfg):
    df = _toy_df(300)
    train, _, _ = split_data(df, cfg)
    X, y = split_xy(train, cfg)

    folds_a = list(make_cv(cfg).split(X, y))
    folds_b = list(make_cv(cfg).split(X, y))

    for (a_train, a_val), (b_train, b_val) in zip(folds_a, folds_b):
        np.testing.assert_array_equal(a_train, b_train)
        np.testing.assert_array_equal(a_val, b_val)


def test_models_do_not_include_id_or_target(cfg):
    target = cfg["data"]["target"]
    models = build_models(cfg)

    assert set(models) == set(PARAM_SPACES) | {"baseline_prior"}
    for pipe in models.values():
        assert set(pipe.named_steps) == {"prep", "model"}
        prep = pipe.named_steps["prep"]
        for _, _, columns in prep.transformers:
            assert "ID" not in columns
            assert target not in columns
            assert len(columns) > 0


def test_make_search_configuration(cfg):
    model = build_models(cfg)["logreg_l2"]
    search = make_search(model, PARAM_SPACES["logreg_l2"], cfg, n_iter=3)

    assert search.n_iter == 3
    assert search.scoring == "roc_auc"
    assert search.cv.get_n_splits() == cfg["cv"]["n_splits"]
    assert search.refit is True


def test_load_splits_missing_file(cfg, tmp_path):
    df = _toy_df(10)
    with pytest.raises(FileNotFoundError, match="Split não encontrado"):
        load_splits(df, cfg, path=tmp_path / "nao_existe.json")


def test_search_iterations_defined():
    assert set(SEARCH_ITER) == set(PARAM_SPACES)
    assert all(value >= 1 for value in SEARCH_ITER.values())


def test_protocol_on_real_data(cfg):
    df = group_rare_levels(load_raw(cfg))
    train, val, test = load_splits(df, cfg)

    assert (len(train), len(val), len(test)) == (18000, 6000, 6000)

    audit = audit_leakage(train, val, cfg)

    assert audit["passed"], [name for name, ok in audit["checks"].items() if not ok]
    assert audit["n_features_in"] == 23
    assert audit["n_features_out"] == 30
    assert audit["onehot_categories"]["SEX"] == ["1", "2"]
    assert audit["onehot_categories"]["EDUCATION"] == ["1", "2", "3", RARE_LABEL]
    assert audit["onehot_categories"]["MARRIAGE"] == ["1", "2", "3", RARE_LABEL]
