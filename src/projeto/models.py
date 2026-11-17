"""Famílias de modelos. Pré-processamento DENTRO do Pipeline => ajustado só no treino."""
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier


def _prep(num_cols, scale=True):
    steps = [("imp", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("sc", StandardScaler()))
    return ColumnTransformer([("num", Pipeline(steps), num_cols)])


def build_models(num_cols: list[str], seed: int) -> dict:
    return {
        "baseline_majoritario": Pipeline([("p", _prep(num_cols, False)),
            ("m", DummyClassifier(strategy="prior"))]),
        "logreg_l2": Pipeline([("p", _prep(num_cols)),
            ("m", LogisticRegression(penalty="l2", max_iter=2000, random_state=seed))]),
        "logreg_l1": Pipeline([("p", _prep(num_cols)),
            ("m", LogisticRegression(penalty="l1", solver="saga", max_iter=5000, random_state=seed))]),
        "cart": Pipeline([("p", _prep(num_cols, False)),
            ("m", DecisionTreeClassifier(random_state=seed))]),
        "svm_rbf": Pipeline([("p", _prep(num_cols)),
            ("m", SVC(kernel="rbf", probability=False, random_state=seed))]),
        "random_forest": Pipeline([("p", _prep(num_cols, False)),
            ("m", RandomForestClassifier(n_jobs=-1, random_state=seed))]),
        "xgboost": Pipeline([("p", _prep(num_cols, False)),
            ("m", XGBClassifier(eval_metric="logloss", random_state=seed, n_jobs=-1))]),
    }


# Espaços de busca (Random Search) - ajustar à realidade do dataset
PARAM_GRIDS = {
    "logreg_l2": {"m__C": [1e-3, 1e-2, 1e-1, 1, 10, 100]},
    "logreg_l1": {"m__C": [1e-3, 1e-2, 1e-1, 1, 10, 100]},
    "cart": {"m__max_depth": [2, 3, 5, 8, 12, None], "m__min_samples_leaf": [1, 5, 20, 50]},
    "svm_rbf": {"m__C": [0.1, 1, 10, 100], "m__gamma": ["scale", 1e-3, 1e-2, 1e-1]},
    "random_forest": {"m__n_estimators": [100, 300, 600], "m__max_depth": [None, 6, 12],
                      "m__max_features": ["sqrt", 0.3, 0.5]},
    "xgboost": {"m__n_estimators": [100, 300, 600], "m__max_depth": [2, 3, 5],
                "m__learning_rate": [0.01, 0.05, 0.1, 0.3]},
}
