"""
Evaluación de los modelos en el conjunto de test (que no se ha usado para nada antes).

Métricas:
  - ROC-AUC: capacidad del modelo para ordenar clientes (los que contratan por encima de los que no).
  - PR-AUC (average precision): igual, pero centrada en la clase positiva; más informativa
    que ROC-AUC con un 11 % de positivos.
  - Precisión, recall y F1 con el umbral por defecto (0,5).
  - El accuracy se muestra solo para enseñar que es engañoso (el Dummy saca ~89 %).

TODO (Persona B):
  - Análisis del umbral con costes (coste de una llamada inútil vs. cliente perdido).
  - Curva de ganancia acumulada ("llamando al X % de clientes se capta el Y % de contrataciones").
  - Interpretación: coeficientes de la Regresión Logística e importancia por permutación del RF.
"""

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from config import FIG_DIR, TABLE_DIR


def evaluate_models(models: dict, X_test, y_test, label: str = "base") -> pd.DataFrame:
    """Calcula las métricas de test de cada modelo y guarda la tabla comparativa."""
    rows = []
    for name, pipe in models.items():
        proba = pipe.predict_proba(X_test)[:, 1]
        pred = pipe.predict(X_test)
        rows.append({
            "Modelo": name,
            "ROC_AUC": roc_auc_score(y_test, proba),
            "PR_AUC": average_precision_score(y_test, proba),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred),
            "F1": f1_score(y_test, pred),
            "Accuracy": accuracy_score(y_test, pred),
        })
    results = pd.DataFrame(rows).set_index("Modelo")
    results.to_csv(TABLE_DIR / f"resultados_test_{label}.csv")
    print(results.round(4).to_string())
    return results


def plot_curves(models: dict, X_test, y_test, label: str = "base") -> None:
    """Curvas ROC y precisión-recall de todos los modelos en una misma figura."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for name, pipe in models.items():
        if name == "Dummy":
            continue  # su curva es una diagonal/plana y no aporta
        RocCurveDisplay.from_estimator(pipe, X_test, y_test, name=name, ax=axes[0])
        PrecisionRecallDisplay.from_estimator(pipe, X_test, y_test, name=name, ax=axes[1])
    axes[0].set_title("Curva ROC (test)")
    axes[1].axhline(y_test.mean(), color="gray", linestyle="--", label="Azar (tasa base)")
    axes[1].set_title("Curva precisión-recall (test)")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"curvas_roc_pr_{label}.png", dpi=150)
    plt.close()


def plot_confusion(models: dict, X_test, y_test, label: str = "base") -> None:
    """Matriz de confusión de cada modelo (umbral 0,5)."""
    names = [n for n in models if n != "Dummy"]
    fig, axes = plt.subplots(1, len(names), figsize=(4.5 * len(names), 4))
    for ax, name in zip(axes, names):
        ConfusionMatrixDisplay.from_estimator(models[name], X_test, y_test, ax=ax, colorbar=False)
        ax.set_title(name)
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"matrices_confusion_{label}.png", dpi=150)
    plt.close()
