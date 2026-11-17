"""Pipeline principal: uv run python src/main.py

Etapas (preencher conforme o projeto avança):
 1. carga + sanidade   2. split   3. baseline (gate <= 0.92)
 4. tuning (random search, CV só no treino)   5. ensembles
 6. teste final + calibração + limiar de Bayes   7. interpretabilidade
"""
import json

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

from projeto.config import ROOT, load_config
from projeto.data import load_raw, sanity_report, split_data
from projeto.models import PARAM_GRIDS, build_models


def main():
    cfg = load_config()
    seed = cfg["seed"]
    np.random.seed(seed)
    tgt = cfg["data"]["target"]

    df = load_raw(cfg)
    rep = sanity_report(df, tgt)
    out = ROOT / "reports" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    (out / "sanity.json").write_text(json.dumps(rep, indent=2, default=str))
    print("Sanidade:", rep)

    train, val, _test = split_data(df, cfg)
    feats = [c for c in df.columns if c != tgt]  # TODO: remover colunas com vazamento
    Xtr, ytr = train[feats], train[tgt]
    Xva, yva = val[feats], val[tgt]

    models = build_models(feats, seed)
    cv = StratifiedKFold(cfg["cv"]["n_splits"], shuffle=True, random_state=seed)
    results = {}
    for name, pipe in models.items():
        if name in PARAM_GRIDS:
            pipe = RandomizedSearchCV(
                pipe, PARAM_GRIDS[name], n_iter=cfg["cv"]["n_iter_search"],
                scoring="roc_auc", cv=cv, random_state=seed, n_jobs=-1,
            )
        pipe.fit(Xtr, ytr)
        p = (pipe.predict_proba(Xva)[:, 1] if hasattr(pipe, "predict_proba")
             else pipe.decision_function(Xva))
        results[name] = float(roc_auc_score(yva, p))
        print(f"{name:25s} AUC(val)={results[name]:.4f}")

    (out / "val_results.json").write_text(json.dumps(results, indent=2))
    # TODO: escolher campeão na validação, avaliar UMA vez no teste (Xte),
    #       calibrar, aplicar limiar de Bayes, MDI vs MDA, PDP.


if __name__ == "__main__":
    main()
