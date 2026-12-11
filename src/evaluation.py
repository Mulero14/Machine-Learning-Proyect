"""
Evaluation of the models on the test set (which is not used for anything before this).

Metrics:
  - ROC-AUC: how well the model ranks clients (subscribers above non-subscribers).
  - PR-AUC (average precision): same idea but focused on the positive class; more useful
    than ROC-AUC when only 11 % are positive.
  - Precision, recall and F1 with the default threshold (0.5).
  - Accuracy is only reported to show that it is misleading (the Dummy gets ~89 %).

Business analysis (run_business_analysis):
  - profit_analysis(): picks the decision threshold that gives the highest profit under
    some assumed costs. The threshold is CHOSEN with cross-validated predictions on train
    (cross_val_predict), so the test set is not used to decide anything, and then it is
    EVALUATED on test.
  - plot_cumulative_gains(): cumulative gains curve ("calling X % of the clients we get
    Y % of the subscriptions").
  - interpret_logreg() and interpret_rf_permutation(): Logistic Regression coefficients and
    Random Forest permutation importance. Permutation importance is computed on test only
    to interpret the model, it is not used to select anything.

Costs: the values are ILLUSTRATIVE (arbitrary units): a call costs 1 and each subscription
brings 5. Only the ratio matters, so we also try 3 and 10.
With 5/1, a call only pays off if the client's probability of subscribing is above
1/5 = 20 %, which is higher than the average rate (11.3 %): calling everyone loses money
and the model adds value.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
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
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from config import CV_FOLDS, FIG_DIR, RANDOM_STATE, TABLE_DIR
from data_prep import clean_feature_name

COST_PER_CALL = 1.0
BENEFIT_PER_SUBSCRIPTION = 5.0
BENEFIT_RATIOS = [3, 5, 10]                      # análisis de sensibilidad: beneficio / coste
GAIN_POINTS = [0.10, 0.20, 0.30, 0.40, 0.50]     # % de clientes llamados que se muestran en la tabla
THRESHOLDS = np.round(np.arange(0.01, 1.00, 0.01), 2)


# ---------------------------------------------------------------------------
# Métricas, curvas ROC / precisión-recall y matrices de confusión
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Umbral de decisión con costes
# ---------------------------------------------------------------------------

def _profit(y_true, called, benefit: float, cost: float) -> float:
    """Beneficio neto = beneficio * contrataciones captadas - coste * llamadas realizadas."""
    y_true = np.asarray(y_true)
    called = np.asarray(called, dtype=bool)
    return benefit * y_true[called].sum() - cost * called.sum()


def _profit_curve(y_true, proba, benefit: float, cost: float) -> np.ndarray:
    """Beneficio neto para cada umbral de THRESHOLDS (se llama a quien tenga probabilidad >= umbral)."""
    return np.array([_profit(y_true, proba >= t, benefit, cost) for t in THRESHOLDS])


def _best_threshold(y_true, proba, benefit: float, cost: float) -> float:
    """Umbral de THRESHOLDS que da el beneficio neto más alto."""
    return THRESHOLDS[int(np.argmax(_profit_curve(y_true, proba, benefit, cost)))]


def _summary_row(y_test, called, benefit: float, cost: float) -> dict:
    """Resultado de una regla de llamada en test: % llamado, precisión, recall y beneficio por 1.000 clientes."""
    y_test = np.asarray(y_test)
    n_called = int(called.sum())
    captured = int(y_test[called].sum())
    return {
        "Pct_clientes_llamados": 100 * called.mean(),
        "Precision": captured / n_called if n_called else np.nan,
        "Recall": captured / y_test.sum(),
        "Contrataciones_captadas": captured,
        "Llamadas": n_called,
        "Beneficio_por_1000": _profit(y_test, called, benefit, cost) * 1000 / len(y_test),
    }


def profit_analysis(models: dict, X_train, y_train, X_test, y_test, best_name: str = "RandomForest",
                    benefit: float = BENEFIT_PER_SUBSCRIPTION, cost: float = COST_PER_CALL,
                    label: str = "base") -> pd.DataFrame:
    """
    Análisis del umbral con costes.
      1. Para cada modelo se obtienen probabilidades de validación cruzada en TRAIN
         (cross_val_predict: cada cliente se puntúa con un modelo que no lo ha visto) y se elige
         el umbral que maximiza el beneficio neto. Así el test no se usa para decidir nada.
      2. Se aplica ese umbral al test y se compara con el umbral por defecto (0,5),
         con llamar a todos y con no llamar a nadie.
      3. Sensibilidad: se repite para el mejor modelo con otras proporciones beneficio/coste.
    Los modelos con class_weight="balanced" no dan probabilidades "reales", por eso el umbral
    óptimo no es exactamente coste/beneficio y se busca probando valores.
    Los beneficios se expresan por cada 1.000 clientes.
    """
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    y_test = np.asarray(y_test)
    n_test = len(y_test)

    oof, rows = {}, []
    for name, pipe in models.items():
        if name == "Dummy":
            continue
        oof[name] = cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
        proba_test = pipe.predict_proba(X_test)[:, 1]
        best_t = _best_threshold(y_train, oof[name], benefit, cost)

        for rule, t in [("umbral óptimo (elegido en train)", best_t), ("umbral 0,5 (por defecto)", 0.5)]:
            rows.append({"Modelo": name, "Regla": rule, "Umbral": t,
                         **_summary_row(y_test, proba_test >= t, benefit, cost)})

    for rule, called in [("llamar a todos", np.ones(n_test, dtype=bool)),
                         ("no llamar a nadie", np.zeros(n_test, dtype=bool))]:
        rows.append({"Modelo": "-", "Regla": rule, "Umbral": np.nan,
                     **_summary_row(y_test, called, benefit, cost)})

    res = pd.DataFrame(rows)
    res.to_csv(TABLE_DIR / f"umbral_costes_{label}.csv", index=False)
    print(f"\nUmbral con costes (llamada = {cost}, contratación = {benefit}):")
    print(res.round(3).to_string(index=False))

    # Sensibilidad a la proporción beneficio/coste (mejor modelo)
    proba_test = models[best_name].predict_proba(X_test)[:, 1]
    sens = []
    for ratio in BENEFIT_RATIOS:
        t = _best_threshold(y_train, oof[best_name], ratio * cost, cost)
        row = {"Beneficio/coste": ratio, "Umbral_optimo": t,
               **_summary_row(y_test, proba_test >= t, ratio * cost, cost)}
        row["Beneficio_llamar_a_todos_por_1000"] = _summary_row(
            y_test, np.ones(n_test, dtype=bool), ratio * cost, cost)["Beneficio_por_1000"]
        sens.append(row)
    sens = pd.DataFrame(sens)
    sens.to_csv(TABLE_DIR / f"umbral_sensibilidad_{label}.csv", index=False)
    print(f"\nSensibilidad a beneficio/coste ({best_name}):")
    print(sens.round(3).to_string(index=False))

    # Gráfico: beneficio neto frente al umbral (mejor modelo), en train (validación cruzada) y en test
    t_opt = _best_threshold(y_train, oof[best_name], benefit, cost)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(THRESHOLDS, _profit_curve(y_train, oof[best_name], benefit, cost) * 1000 / len(y_train),
            label="Train (validación cruzada)")
    ax.plot(THRESHOLDS, _profit_curve(y_test, proba_test, benefit, cost) * 1000 / n_test, label="Test")
    ax.axvline(t_opt, color="gray", linestyle="--", label=f"Umbral elegido ({t_opt:.2f})")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set(title=f"Beneficio neto según el umbral ({best_name})", xlabel="Umbral de probabilidad",
           ylabel="Beneficio neto por 1.000 clientes")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"umbral_costes_{label}.png", dpi=150)
    plt.close()
    return res


# ---------------------------------------------------------------------------
# Curva de ganancia acumulada
# ---------------------------------------------------------------------------

def _gains_curve(y_true, proba):
    """
    Ordena a los clientes de mayor a menor probabilidad y calcula, al ir llamándolos en ese orden,
    qué fracción de clientes se ha llamado (x) y qué fracción de contrataciones se ha captado (y).
    """
    y_sorted = np.asarray(y_true)[np.argsort(-proba)]
    x = np.arange(1, len(y_sorted) + 1) / len(y_sorted)
    y = np.cumsum(y_sorted) / y_sorted.sum()
    return np.concatenate([[0], x]), np.concatenate([[0], y])


def plot_cumulative_gains(models: dict, X_test, y_test, label: str = "base") -> pd.DataFrame:
    """Curva de ganancia acumulada de cada modelo y tabla con el % de contrataciones captado."""
    y_test = np.asarray(y_test)
    base_rate = y_test.mean()

    fig, ax = plt.subplots(figsize=(7, 5))
    rows = []
    for name, pipe in models.items():
        if name == "Dummy":
            continue
        x, y = _gains_curve(y_test, pipe.predict_proba(X_test)[:, 1])
        ax.plot(100 * x, 100 * y, label=name)
        row = {"Modelo": name}
        for g in GAIN_POINTS:
            row[f"Top_{int(g * 100)}%"] = 100 * float(np.interp(g, x, y))
        rows.append(row)

    ax.plot([0, 100], [0, 100], color="gray", linestyle="--", label="Azar")
    ax.plot([0, 100 * base_rate, 100], [0, 100, 100], color="black", linestyle=":", label="Modelo perfecto")
    ax.set(title="Curva de ganancia acumulada (test)", xlabel="% de clientes llamados (ordenados por probabilidad)",
           ylabel="% de contrataciones captadas", xlim=(0, 100), ylim=(0, 101))
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"curva_ganancia_acumulada_{label}.png", dpi=150)
    plt.close()

    gains = pd.DataFrame(rows).set_index("Modelo")
    gains.to_csv(TABLE_DIR / f"ganancia_acumulada_{label}.csv")
    print("\n% de contrataciones captadas llamando al top X % de clientes (test):")
    print(gains.round(1).to_string())
    return gains


# ---------------------------------------------------------------------------
# Interpretación de los modelos
# ---------------------------------------------------------------------------

def interpret_logreg(pipe, top: int = 10, label: str = "base") -> pd.DataFrame:
    """
    Coeficientes de la Regresión Logística (variables numéricas estandarizadas).
    Un coeficiente positivo aumenta la probabilidad de contratar; uno negativo la reduce.
    Cuidado: las variables económicas están muy correlacionadas entre sí, así que sus
    coeficientes por separado no se pueden interpretar (pueden salir con el signo "al revés").
    """
    names = [clean_feature_name(n) for n in pipe.named_steps["prep"].get_feature_names_out()]
    coefs = pipe.named_steps["clf"].coef_[0]
    df = pd.DataFrame({"variable": names, "coeficiente": coefs, "odds_ratio": np.exp(coefs)})
    df = df.sort_values("coeficiente", ascending=False).reset_index(drop=True)
    df.to_csv(TABLE_DIR / f"logreg_coeficientes_{label}.csv", index=False)

    # Gráfico: los 'top' coeficientes más positivos y los 'top' más negativos
    sel = pd.concat([df.head(top), df.tail(top)])
    fig, ax = plt.subplots(figsize=(8, 6.5))
    ax.barh(sel["variable"][::-1], sel["coeficiente"][::-1],
            color=["tab:red" if c < 0 else "tab:blue" for c in sel["coeficiente"][::-1]])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set(title=f"Regresión Logística: {top} coeficientes más positivos y {top} más negativos",
           xlabel="Coeficiente (azul: aumenta la probabilidad de contratar)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"logreg_coeficientes_{label}.png", dpi=150)
    plt.close()
    print(f"\nRegresión Logística: coeficientes más positivos\n{df.head(top).round(3).to_string(index=False)}")
    print(f"\nRegresión Logística: coeficientes más negativos\n{df.tail(top).round(3).to_string(index=False)}")
    return df


def interpret_rf_permutation(pipe, X_test, y_test, n_repeats: int = 10, label: str = "base") -> pd.DataFrame:
    """
    Importancia por permutación del Random Forest en test: se baraja una variable cada vez y se
    mide cuánto baja la PR-AUC. Cuanto más baja, más depende el modelo de esa variable.
    """
    r = permutation_importance(pipe, X_test, y_test, scoring="average_precision",
                               n_repeats=n_repeats, random_state=RANDOM_STATE, n_jobs=1)
    df = pd.DataFrame({
        "variable": X_test.columns,
        "caida_PR_AUC_media": r.importances_mean,
        "desv": r.importances_std,
    }).sort_values("caida_PR_AUC_media", ascending=False).reset_index(drop=True)
    df.to_csv(TABLE_DIR / f"rf_importancia_permutacion_{label}.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    d = df[::-1]
    ax.barh(d["variable"], d["caida_PR_AUC_media"], xerr=d["desv"], color="tab:green")
    ax.set(title="Random Forest: importancia por permutación (test)",
           xlabel="Caída media de la PR-AUC al barajar la variable")
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"rf_importancia_permutacion_{label}.png", dpi=150)
    plt.close()
    print(f"\nRandom Forest: importancia por permutación\n{df.round(4).to_string(index=False)}")
    return df


def run_business_analysis(models: dict, X_train, y_train, X_test, y_test, label: str = "base") -> None:
    """Ejecuta el análisis de umbral con costes, la curva de ganancia y la interpretación de modelos."""
    profit_analysis(models, X_train, y_train, X_test, y_test, label=label)
    plot_cumulative_gains(models, X_test, y_test, label=label)
    interpret_logreg(models["LogReg"], label=label)
    interpret_rf_permutation(models["RandomForest"], X_test, y_test, label=label)
