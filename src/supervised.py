"""
Modelos supervisados para predecir si un cliente contratará el depósito ('target').

Modelos comparados:
  - Dummy (referencia): siempre predice "no contrata". Sirve para demostrar que el
    accuracy no es una métrica válida con clases desequilibradas (acertaría ~89 % sin aprender).
  - Regresión Logística: modelo lineal, muy interpretable (coeficientes).
  - CART (árbol de decisión): no lineal e interpretable (se puede dibujar).
  - Random Forest: conjunto de árboles, normalmente más preciso pero menos interpretable.

Hiperparámetros: se ajustan con GridSearchCV + validación cruzada estratificada de 5 particiones,
SOLO con los datos de train. Métrica de selección: average precision (área bajo la curva
precisión-recall), adecuada cuando la clase positiva es minoritaria (~11 %).

TODO (Persona C):
  - Revisar/ampliar las rejillas de hiperparámetros si da tiempo.
  - Experimento E1: con vs sin 'duration'  -> clean_data(df, keep_duration=True).
  - Experimento E2: con vs sin el segmento de K-Means como variable -> add_segment_feature().
  - Experimento E3: sensibilidad del CART a max_depth (gráfico de la métrica frente a la profundidad).
"""

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from config import CV_FOLDS, RANDOM_STATE, TABLE_DIR
from data_prep import build_preprocessor

SCORING = "average_precision"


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
                "clf__max_depth": [3, 5, 8, 12],
                "clf__min_samples_leaf": [20, 50, 100],
            },
        ),
        "RandomForest": (
            RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                   n_jobs=-1, random_state=RANDOM_STATE),
            {
                "clf__max_depth": [8, 12],
                "clf__min_samples_leaf": [10, 30],
                "clf__max_features": ["sqrt", 0.3],
            },
        ),
    }


def build_model_pipeline(model, num_cols, cat_cols) -> Pipeline:
    """Pipeline = preprocesado (ajustado solo con train) + clasificador."""
    return Pipeline([
        ("prep", build_preprocessor(num_cols, cat_cols)),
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
