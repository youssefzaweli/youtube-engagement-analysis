"""Peut-on prédire, AVANT publication, si une vidéo en tendance aura un fort engagement ?

Cible : la vidéo est dans le quart supérieur du taux d'engagement
((likes + commentaires) / vues).

Point important : on découpe train / test PAR CHAÎNE (GroupShuffleSplit).
Sinon, le modèle verrait des vidéos d'une même chaîne dans les deux jeux
et apprendrait "qui est la chaîne" au lieu de "ce qui marche".
"""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, OrdinalEncoder

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare import load_videos  # noqa: E402
from features import add_features, NUMERIC_FEATURES, CATEGORICAL_FEATURES  # noqa: E402

REPORTS = Path(__file__).resolve().parents[1] / "reports"
SEED = 42


def make_dataset():
    v = add_features(load_videos())
    threshold = v["engagement_rate"].quantile(0.75)
    y = (v["engagement_rate"] >= threshold).astype(int)
    X = v[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    groups = v["channel_title"]
    return X, y, groups, threshold


def build_models():
    linear_prep = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])
    tree_prep = ColumnTransformer([
        ("num", "passthrough", NUMERIC_FEATURES),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORICAL_FEATURES),
    ])
    n_num = len(NUMERIC_FEATURES)
    cat_mask = [False] * n_num + [True]
    return {
        "Baseline (hasard)": DummyClassifier(strategy="prior"),
        "Régression logistique": Pipeline([
            ("prep", linear_prep),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]),
        "Gradient Boosting": Pipeline([
            ("prep", tree_prep),
            ("clf", HistGradientBoostingClassifier(
                max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                categorical_features=cat_mask, random_state=SEED,
            )),
        ]),
    }


def main():
    X, y, groups, threshold = make_dataset()
    split = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED)
    train_idx, test_idx = next(split.split(X, y, groups))
    X_tr, X_te, y_tr, y_te = X.iloc[train_idx], X.iloc[test_idx], y.iloc[train_idx], y.iloc[test_idx]

    print(f"Seuil 'fort engagement' : {threshold:.2%}")
    print(f"Train : {len(X_tr)} vidéos / Test : {len(X_te)} vidéos (chaînes différentes)\n")

    results, models = {}, build_models()
    for name, model in models.items():
        model.fit(X_tr, y_tr)
        proba = model.predict_proba(X_te)[:, 1]
        results[name] = {
            "roc_auc": round(roc_auc_score(y_te, proba), 3),
            "pr_auc": round(average_precision_score(y_te, proba), 3),
        }
        print(f"{name:25s} ROC AUC = {results[name]['roc_auc']:.3f}   PR AUC = {results[name]['pr_auc']:.3f}")

    best = models["Gradient Boosting"]
    imp = permutation_importance(best, X_te, y_te, scoring="roc_auc", n_repeats=10, random_state=SEED)
    importance = (
        pd.Series(imp.importances_mean, index=X_te.columns)
        .sort_values(ascending=False)
        .round(4)
    )
    print("\nImportance des variables (baisse d'AUC quand on les mélange) :")
    print(importance.head(10).to_string())

    REPORTS.mkdir(exist_ok=True)
    importance.to_csv(REPORTS / "feature_importance.csv", header=["auc_drop"])
    with open(REPORTS / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({"threshold": round(float(threshold), 4), "n_train": len(X_tr),
                   "n_test": len(X_te), "models": results}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
