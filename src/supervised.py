"""
Supervised models to predict whether a client will subscribe the deposit ('target').

Models we compare:
  - Dummy (baseline): always predicts "no". It shows why accuracy is not a good metric
    with imbalanced classes (it gets ~89 % without learning anything).
  - Logistic Regression: linear and very easy to interpret (coefficients).
  - CART (decision tree): non-linear, also interpretable (we can draw it).
  - Random Forest: 200 trees, usually more accurate but harder to interpret.

Hyperparameters are tuned with GridSearchCV and 5-fold stratified cross-validation,
using ONLY the training set. We optimise average precision (area under the
precision-recall curve) because the positive class is small (~11 %).

Experiments (run from main.py):
  - E1: with vs. without 'duration' -> how big the data leakage is.
  - E2: with vs. without the K-Means segment as a feature -> add_segment_feature().
    Note: K-Means is fitted once on the whole training set, before the CV folds. It never
    sees the target, so this small leak should not change the results.
  - E3: how CART changes with max_depth -> plot_cart_depth_sensitivity() (bias vs. variance).
plot_shallow_cart() also draws a depth-3 tree so we can read its rules.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, plot_tree

from config import CV_FOLDS, FIG_DIR, RANDOM_STATE, TABLE_DIR
from data_prep import build_preprocessor, clean_feature_name

SCORING = "average_precision"
CART_DEPTHS = [1, 2, 3, 5, 8, 12, 16, 20, None]   # profundidades probadas en el experimento E3


def get_models_and_grids() -> dict:
    """
    Devuelve, para cada modelo, el estimador y la rejilla de hiperparámetros a probar.
    class_weight="balanced" da más peso a la clase minoritaria (los que contratan).
    Los nombres de los parámetros llevan el prefijo 'clf__' porque el modelo va dentro de un Pipeline.
    """
    return {
        "Dummy": (
            DummyClassifier(strategy="most_frequent"),
            {},  # sin hiperparámetros
        ),
        "LogReg": (
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE),
            {"clf__C": [0.01, 0.1, 1, 10]},  # inversa de la regularización: C pequeño = más regularización
        ),
        "CART": (
            DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE),
            {
                "clf__max_depth": [3, 5, 8, 12, 16, 20, None],
                "clf__min_samples_leaf": [20, 50, 100],
            },
        ),
        "RandomForest": (
            # n_jobs=1 porque GridSearchCV ya reparte el trabajo entre los núcleos del ordenador
            RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                   n_jobs=1, random_state=RANDOM_STATE),
            {
                "clf__max_depth": [8, 12, 16, None],
                "clf__min_samples_leaf": [5, 10, 30],
                "clf__max_features": ["sqrt", 0.3],
            },
        ),
    }


def build_model_pipeline(model, num_cols, cat_cols, scale_numeric: bool = True) -> Pipeline:
    """Pipeline = preprocesado (ajustado solo con train) + clasificador."""
    return Pipeline([
        ("prep", build_preprocessor(num_cols, cat_cols, scale_numeric=scale_numeric)),
        ("clf", model),
    ])


def add_segment_feature(X: pd.DataFrame, clusters) -> pd.DataFrame:
    """Añade el segmento de K-Means como variable categórica (para el experimento E2)."""
    X = X.copy()
    X["segmento"] = pd.Series(clusters, index=X.index).astype(str)
    return X


def train_models(X_train, y_train, num_cols, cat_cols, label: str = "base") -> dict:
    """
    Ajusta cada modelo con GridSearchCV en train y devuelve los mejores pipelines.
    Guarda una tabla con los mejores hiperparámetros y la puntuación de validación cruzada.
    """
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    fitted, rows = {}, []

    for name, (model, grid) in get_models_and_grids().items():
        pipe = build_model_pipeline(model, num_cols, cat_cols)
        search = GridSearchCV(pipe, grid, scoring=SCORING, cv=cv, n_jobs=-1, refit=True)
        search.fit(X_train, y_train)
        fitted[name] = search.best_estimator_

        best_idx = search.best_index_
        rows.append({
            "Modelo": name,
            "Mejores_hiperparametros": search.best_params_,
            f"CV_{SCORING}_media": search.cv_results_["mean_test_score"][best_idx],
            f"CV_{SCORING}_desv": search.cv_results_["std_test_score"][best_idx],
        })
        print(f"  {name}: CV {SCORING} = {rows[-1][f'CV_{SCORING}_media']:.4f} "
              f"(± {rows[-1][f'CV_{SCORING}_desv']:.4f}) | {search.best_params_}")

    pd.DataFrame(rows).to_csv(TABLE_DIR / f"gridsearch_{label}.csv", index=False)
    return fitted


def plot_cart_depth_sensitivity(X_train, y_train, num_cols, cat_cols, min_samples_leaf: int = 50) -> pd.DataFrame:
    """
    Experimento E3: cómo cambia el CART al aumentar su profundidad (max_depth).
    Para cada profundidad se calcula la PR-AUC en train y en validación cruzada:
      - poca profundidad -> train y validación bajos (sesgo alto, el árbol es demasiado simple),
      - mucha profundidad -> train sigue subiendo pero validación se estanca (varianza alta,
        el árbol memoriza el train = sobreajuste).
    Guarda la tabla y el gráfico.
    """
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    records = []

    for depth in CART_DEPTHS:
        tree = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=min_samples_leaf,
                                      class_weight="balanced", random_state=RANDOM_STATE)
        pipe = build_model_pipeline(tree, num_cols, cat_cols)
        scores = cross_validate(pipe, X_train, y_train, cv=cv,
                                scoring=["average_precision", "roc_auc"],
                                return_train_score=True, n_jobs=-1)
        records.append({
            "max_depth": "None" if depth is None else depth,
            "train_pr_auc": scores["train_average_precision"].mean(),
            "val_pr_auc_mean": scores["test_average_precision"].mean(),
            "val_pr_auc_std": scores["test_average_precision"].std(),
            "train_roc_auc": scores["train_roc_auc"].mean(),
            "val_roc_auc_mean": scores["test_roc_auc"].mean(),
        })

    df_sens = pd.DataFrame(records)
    df_sens.to_csv(TABLE_DIR / "e3_sensibilidad_cart.csv", index=False)

    # Gráfico: PR-AUC en train y en validación (con su desviación) frente a la profundidad
    x_pos = np.arange(len(df_sens))
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(x_pos, df_sens["train_pr_auc"], marker="o", label="Train (PR-AUC)")
    ax.errorbar(x_pos, df_sens["val_pr_auc_mean"], yerr=df_sens["val_pr_auc_std"],
                marker="s", capsize=4, label="Validación CV 5-fold (PR-AUC)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(df_sens["max_depth"].astype(str))
    ax.set_title("Sensibilidad del CART a max_depth (sesgo vs. varianza)")
    ax.set_xlabel("max_depth")
    ax.set_ylabel("Average Precision (PR-AUC)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "e3_sensibilidad_cart.png", dpi=150)
    plt.close()
    return df_sens


def plot_shallow_cart(X_train, y_train, num_cols, cat_cols, max_depth: int = 3) -> None:
    """
    Dibuja un árbol CART poco profundo (por defecto 3 niveles) para interpretar sus reglas.
    Las variables numéricas NO se escalan aquí, para que los cortes se lean en sus unidades
    reales (p. ej. "nr.employed <= 5088"). Al árbol la escala no le afecta.
    """
    tree = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=50,
                                  class_weight="balanced", random_state=RANDOM_STATE)
    pipe = build_model_pipeline(tree, num_cols, cat_cols, scale_numeric=False)
    pipe.fit(X_train, y_train)

    feature_names = [clean_feature_name(n) for n in pipe.named_steps["prep"].get_feature_names_out()]

    fig, ax = plt.subplots(figsize=(20, 9))
    plot_tree(pipe.named_steps["clf"], feature_names=feature_names,
              class_names=["No contrata", "Contrata"], filled=True, rounded=True,
              impurity=False, proportion=True, precision=2, fontsize=10, ax=ax)
    ax.set_title(f"Árbol CART interpretativo (max_depth={max_depth})")
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"cart_profundidad_{max_depth}.png", dpi=150)
    plt.close()
