"""
Evaluación de los modelos en el conjunto de test (que no se ha usado para nada antes).

Métricas:
  - ROC-AUC: capacidad del modelo para ordenar clientes (los que contratan por encima de los que no).
  - PR-AUC (average precision): igual, pero centrada en la clase positiva; más informativa
    que ROC-AUC con un 11 % de positivos.
  - Precisión, recall y F1 con el umbral por defecto (0,5).
  - El accuracy se muestra solo para enseñar que es engañoso (el Dummy saca ~89 %).

Análisis de negocio (Persona B; cambios marcados en el código con '<<< NUEVO'):
  - profit_analysis(): umbral de decisión con costes. El umbral se ELIGE con predicciones
    out-of-fold sobre train (el test no se usa para decidir nada) y se EVALÚA en test.
  - plot_cumulative_gains(): curva de ganancia acumulada ("llamando al X % de clientes se capta el
    Y % de las contrataciones").
  - interpret_logreg() e interpret_rf_permutation(): coeficientes de la Regresión Logística e
    importancia por permutación del Random Forest.
  - run_business_analysis(): ejecuta todo lo anterior.

Costes: son valores ILUSTRATIVOS (unidades arbitrarias). Sustituirlos por los reales del banco cuando
se tengan; solo importa la proporción beneficio/coste.
"""

import matplotlib.pyplot as plt
import numpy as np  # <<< NUEVO (Persona B)
import pandas as pd
from sklearn.base import clone  # <<< NUEVO (Persona B)
from sklearn.inspection import permutation_importance  # <<< NUEVO (Persona B)
from sklearn.model_selection import StratifiedKFold  # <<< NUEVO (Persona B)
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
    roc_curve,  # <<< NUEVO (Persona B)
)

from config import CV_FOLDS, FIG_DIR, RANDOM_STATE, TABLE_DIR  # <<< NUEVO (Persona B): CV_FOLDS, RANDOM_STATE

# constantes del análisis de costes y de la curva de ganancia
# Costes ilustrativos: una llamada cuesta 1 y cada depósito contratado aporta 5.
# Con estos valores, para que llamar a un cliente compense hace falta una probabilidad de éxito > 1/5 = 20 %,
# por encima de la tasa base (11,3 %): llamar a todos pierde dinero y el modelo aporta valor.
COST_PER_CALL = 1.0
BENEFIT_PER_SUBSCRIPTION = 5.0
BENEFIT_RATIOS = [3, 5, 10]   # análisis de sensibilidad: beneficio / coste
GAIN_POINTS = [0.10, 0.20, 0.30, 0.40, 0.50]   # % de clientes llamados que se tabulan
THRESHOLDS = np.round(np.arange(0.01, 1.00, 0.01), 2)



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



# Umbral de decisión con costes

def _profit(y_true, called, benefit: float, cost: float) -> float:
    """Beneficio neto = beneficio * contrataciones captadas - coste * llamadas realizadas."""
    y_true = np.asarray(y_true)
    called = np.asarray(called, dtype=bool)
    return benefit * y_true[called].sum() - cost * called.sum()


def _profit_curve(y_true, proba, benefit: float, cost: float) -> np.ndarray:
    """Beneficio neto para cada umbral de THRESHOLDS (se llama a quien tenga proba >= umbral)."""
    return np.array([_profit(y_true, proba >= t, benefit, cost) for t in THRESHOLDS])


def _oof_proba(pipe, X_train, y_train) -> np.ndarray:
    """Probabilidades out-of-fold en train: cada cliente se puntúa con un modelo que no lo ha visto."""
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    y_arr = np.asarray(y_train)
    oof = np.zeros(len(y_arr))
    for idx_fit, idx_val in cv.split(X_train, y_arr):
        modelo = clone(pipe).fit(X_train.iloc[idx_fit], y_arr[idx_fit])
        oof[idx_val] = modelo.predict_proba(X_train.iloc[idx_val])[:, 1]
    return oof


def profit_analysis(models: dict, X_train, y_train, X_test, y_test, best_name: str = "RandomForest",
                    benefit: float = BENEFIT_PER_SUBSCRIPTION, cost: float = COST_PER_CALL,
                    label: str = "base") -> pd.DataFrame:
    """
    Análisis del umbral con costes.
      1. Para cada modelo se eligen el umbral que maximiza el beneficio neto con predicciones
         out-of-fold en TRAIN (así el test sigue sin usarse para decidir).
      2. Se aplica ese umbral al test y se compara con: no llamar a nadie (beneficio 0),
         llamar a todos y usar el umbral por defecto 0,5.
    Las probabilidades de modelos con class_weight="balanced" no están calibradas, por eso el umbral
    óptimo no coincide con la fórmula teórica coste/beneficio y se busca empíricamente.
    Beneficios expresados por cada 1.000 clientes de la lista.
    """
    y_test = np.asarray(y_test)
    n_test = len(y_test)
    per_1000 = 1000 / n_test

    oof, rows = {}, []
    for name, pipe in models.items():
        if name == "Dummy":
            continue
        oof[name] = _oof_proba(pipe, X_train, y_train)
        proba_test = pipe.predict_proba(X_test)[:, 1]
        best_t = THRESHOLDS[int(np.argmax(_profit_curve(y_train, oof[name], benefit, cost)))]

        for regla, t in [("umbral óptimo (elegido en train)", best_t), ("umbral 0,5 (por defecto)", 0.5)]:
            called = proba_test >= t
            tp = int(y_test[called].sum())
            rows.append({
                "Modelo": name,
                "Regla": regla,
                "Umbral": t,
                "Pct_clientes_llamados": 100 * called.mean(),
                "Precision": tp / called.sum() if called.sum() else np.nan,
                "Recall": tp / y_test.sum(),
                "Contrataciones_captadas": tp,
                "Llamadas": int(called.sum()),
                "Beneficio_por_1000": _profit(y_test, called, benefit, cost) * per_1000,
            })

    for nombre, called in [("llamar a todos", np.ones(n_test, dtype=bool)),
                           ("no llamar a nadie", np.zeros(n_test, dtype=bool))]:
        tp = int(y_test[called].sum())
        rows.append({
            "Modelo": "-", "Regla": nombre, "Umbral": np.nan,
            "Pct_clientes_llamados": 100 * called.mean(),
            "Precision": tp / called.sum() if called.sum() else np.nan,
            "Recall": tp / y_test.sum(),
            "Contrataciones_captadas": tp, "Llamadas": int(called.sum()),
            "Beneficio_por_1000": _profit(y_test, called, benefit, cost) * per_1000,
        })

    res = pd.DataFrame(rows)
    res.to_csv(TABLE_DIR / f"umbral_costes_{label}.csv", index=False)
    print(f"\nUmbral con costes (llamada = {cost}, contratación = {benefit}):")
    print(res.round(3).to_string(index=False))

    # Sensibilidad a la relación beneficio/coste para el mejor modelo
    pipe = models[best_name]
    proba_test = pipe.predict_proba(X_test)[:, 1]
    sens = []
    for ratio in BENEFIT_RATIOS:
        t = THRESHOLDS[int(np.argmax(_profit_curve(y_train, oof[best_name], ratio * cost, cost)))]
        called = proba_test >= t
        tp = int(y_test[called].sum())
        sens.append({
            "Beneficio/coste": ratio,
            "Umbral_optimo": t,
            "Pct_clientes_llamados": 100 * called.mean(),
            "Precision": tp / called.sum() if called.sum() else np.nan,
            "Recall": tp / y_test.sum(),
            "Beneficio_por_1000": _profit(y_test, called, ratio * cost, cost) * per_1000,
            "Beneficio_llamar_a_todos_por_1000": _profit(y_test, np.ones(n_test, dtype=bool), ratio * cost, cost) * per_1000,
        })
    sens = pd.DataFrame(sens)
    sens.to_csv(TABLE_DIR / f"umbral_sensibilidad_{label}.csv", index=False)
    print(f"\nSensibilidad a beneficio/coste ({best_name}):")
    print(sens.round(3).to_string(index=False))

    # Figura: beneficio neto frente al umbral (mejor modelo), OOF-train y test
    t_opt = THRESHOLDS[int(np.argmax(_profit_curve(y_train, oof[best_name], benefit, cost)))]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(THRESHOLDS, _profit_curve(y_train, oof[best_name], benefit, cost) * 1000 / len(y_train),
            label="Train (out-of-fold)")
    ax.plot(THRESHOLDS, _profit_curve(y_test, proba_test, benefit, cost) * per_1000, label="Test")
    ax.axvline(t_opt, color="gray", linestyle="--", label=f"Umbral elegido ({t_opt:.2f})")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set(title=f"Beneficio neto según el umbral ({best_name})", xlabel="Umbral de probabilidad",
           ylabel="Beneficio neto por 1.000 clientes")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"umbral_costes_{label}.png", dpi=150)
    plt.close()
    return res


# Curva de ganancia acumulada


def _gains_curve(y_true, proba):
    """
    Puntos al llamar en orden decreciente de probabilidad. Se calcula con roc_curve para tratar bien los empates
    """
    y_true = np.asarray(y_true)
    p, n = y_true.sum(), (1 - y_true).sum()
    fpr, tpr, _ = roc_curve(y_true, proba)
    return (tpr * p + fpr * n) / (p + n), tpr


def plot_cumulative_gains(models: dict, X_test, y_test, label: str = "base") -> pd.DataFrame:
    """Curva de ganancia acumulada de cada modelo y tabla con el % de contrataciones captado."""
    y_test = np.asarray(y_test)
    base = y_test.mean()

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
    ax.plot([0, 100 * base, 100], [0, 100, 100], color="black", linestyle=":", label="Modelo perfecto")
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



# Interpretación de los modelos


def _clean_feature_name(name: str) -> str:
    """'num__age' -> 'age'"""
    if name.startswith("num__"):
        return name[len("num__"):]
    name = name[len("cat__"):]
    for col in ["job", "marital", "education", "housing", "loan", "contact", "month", "day_of_week", "poutcome"]:
        if name.startswith(col + "_"):
            return f"{col} = {name[len(col) + 1:]}"
    return name


def interpret_logreg(pipe, top: int = 10, label: str = "base") -> pd.DataFrame:
    """
    Coeficientes de la Regresión Logística
    Un coeficiente positivo aumenta la probabilidad de contratar
    """
    names = [_clean_feature_name(n) for n in pipe.named_steps["prep"].get_feature_names_out()]
    coefs = pipe.named_steps["clf"].coef_[0]
    df = pd.DataFrame({"variable": names, "coeficiente": coefs, "odds_ratio": np.exp(coefs)})
    df = df.sort_values("coeficiente", ascending=False).reset_index(drop=True)
    df.to_csv(TABLE_DIR / f"logreg_coeficientes_{label}.csv", index=False)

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
    Importancia por permutación del Random Forest sobre test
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
