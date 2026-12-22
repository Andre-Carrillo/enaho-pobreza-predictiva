"""Entrena y evalúa modelos de pobreza con validación temporal y pesos muestrales.

Esquema temporal (sin fuga de información):
    Entrenamiento: ENAHO 2022–2023 (67,000+ hogares)
    Validación / calibración: ENAHO 2024
    Prueba (holdout): ENAHO 2025

Uso:
    python -m src.entrenar_modelos
"""
from __future__ import annotations

import json
import time
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss,
    f1_score, log_loss, precision_score, recall_score, roc_auc_score,
    roc_curve, precision_recall_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
FIG = ROOT / "reports" / "figuras"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
SEED = 42
plt.rcParams.update({"figure.dpi": 130, "font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold"})

COLORES = {"Logística": "#64748b", "Random Forest": "#0ea5e9", "LightGBM": "#1d4ed8"}


def cargar_datos():
    df = pd.read_parquet(PROCESSED / "enaho_hogares.parquet")
    meta = json.loads((PROCESSED / "features.json").read_text())
    return df, meta["features_numericas"], meta["features_categoricas"]


def construir_preprocesador(numericas: list[str], categoricas: list[str]) -> ColumnTransformer:
    num = Pipeline([
        ("imputar", SimpleImputer(strategy="median")),
        ("escalar", StandardScaler()),
    ])
    cat = Pipeline([
        ("imputar", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([("num", num, numericas), ("cat", cat, categoricas)])


def metricas(y: np.ndarray, p: np.ndarray, w: np.ndarray | None = None, umbral: float = 0.5) -> dict:
    y_hat = (p >= umbral).astype(int)
    return {
        "auc": roc_auc_score(y, p, sample_weight=w),
        "pr_auc": average_precision_score(y, p, sample_weight=w),
        "brier": brier_score_loss(y, p, sample_weight=w),
        "log_loss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), sample_weight=w),
        "accuracy": accuracy_score(y, y_hat, sample_weight=w),
        "precision": precision_score(y, y_hat, sample_weight=w, zero_division=0),
        "recall": recall_score(y, y_hat, sample_weight=w, zero_division=0),
        "f1": f1_score(y, y_hat, sample_weight=w, zero_division=0),
        "tasa_predicha_pct": float(100 * np.average(y_hat, weights=w)) if w is not None else float(100 * y_hat.mean()),
        "tasa_observada_pct": float(100 * np.average(y, weights=w)) if w is not None else float(100 * y.mean()),
    }


def umbral_f1(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
    grid = np.linspace(0.10, 0.90, 161)
    f1s = [f1_score(y, (p >= t).astype(int), sample_weight=w) for t in grid]
    return float(grid[int(np.argmax(f1s))])


def curvas_roc(y, preds: dict[str, np.ndarray], w, ruta: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for nombre, p in preds.items():
        fpr, tpr, _ = roc_curve(y, p, sample_weight=w)
        auc = roc_auc_score(y, p, sample_weight=w)
        axes[0].plot(fpr, tpr, label=f"{nombre} (AUC={auc:.3f})", color=COLORES.get(nombre, None), lw=2)
        prec, rec, _ = precision_recall_curve(y, p, sample_weight=w)
        ap = average_precision_score(y, p, sample_weight=w)
        axes[1].plot(rec, prec, label=f"{nombre} (PR-AUC={ap:.3f})", color=COLORES.get(nombre, None), lw=2)
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    axes[0].set(title="Curva ROC — prueba 2025 (ponderada)", xlabel="Falsos positivos", ylabel="Verdaderos positivos")
    axes[1].axhline(y.mean(), ls="--", color="k", lw=1, alpha=0.5)
    axes[1].set(title="Curva Precisión–Recall — prueba 2025", xlabel="Recall", ylabel="Precisión")
    for ax in axes:
        ax.legend(frameon=False, fontsize=8.5)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(ruta, bbox_inches="tight")
    plt.close(fig)


def calibracion_ponderada(y: np.ndarray, p: np.ndarray, w: np.ndarray, n_bins: int = 10):
    """Curva de confiabilidad con bins de igual peso poblacional (pesos muestrales)."""
    orden = np.argsort(p, kind="mergesort")
    p, y, w = p[orden], y[orden], w[orden]
    cw = np.cumsum(w)
    cw = cw / cw[-1]
    bins = np.minimum((cw * n_bins).astype(int), n_bins - 1)
    prob_media, obs = [], []
    for b in range(n_bins):
        m = bins == b
        if m.any():
            prob_media.append(float(np.average(p[m], weights=w[m])))
            obs.append(float(np.average(y[m], weights=w[m])))
    return np.array(obs), np.array(prob_media)


def grafico_calibracion(y, preds: dict[str, np.ndarray], w, ruta: Path) -> pd.DataFrame:
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    filas = []
    for nombre, p in preds.items():
        frac_pos, mean_pred = calibracion_ponderada(y, p, w, n_bins=10)
        filas += [{"modelo": nombre, "prob_media": float(mp), "frecuencia_observada": float(fp)} for mp, fp in zip(mean_pred, frac_pos)]
        ax.plot(mean_pred, frac_pos, "o-", lw=2, ms=5, label=nombre, color=COLORES.get(nombre, "#334155"))
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6)
    ax.set(title="Calibración en prueba 2025 (deciles ponderados)", xlabel="Probabilidad predicha", ylabel="Frecuencia observada de pobreza")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(ruta, bbox_inches="tight")
    plt.close(fig)
    out = pd.DataFrame(filas)
    out.to_csv(REPORTS / "calibracion.csv", index=False)
    return out


def nombres_shap(pre: ColumnTransformer, categoricas: list[str]) -> list[str]:
    nombres = list(pre.get_feature_names_out())
    cats = sorted(categoricas, key=len, reverse=True)
    salida = []
    for n in nombres:
        if n.startswith("num__"):
            salida.append(n.split("__", 1)[1])
        else:
            limpio = n.split("__", 1)[1]
            origen = next((c for c in cats if limpio.startswith(c + "_")), limpio)
            salida.append(origen)
    return salida


def calcular_shap(modelo: Pipeline, X_sample: pd.DataFrame, categoricas: list[str], ruta_prefijo: Path):
    import shap
    pre = modelo.named_steps["pre"]
    clf = modelo.named_steps["model"]
    Xt = pre.transform(X_sample)
    explainer = shap.TreeExplainer(clf)
    shap_vals = explainer.shap_values(Xt)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]
    if shap_vals.ndim == 3:
        shap_vals = shap_vals[:, :, 1]
    grupos = nombres_shap(pre, categoricas)

    # Agregar contribuciones one-hot a su variable original
    df_sv = pd.DataFrame(shap_vals, columns=grupos)
    shap_agrupado = df_sv.T.groupby(level=0).sum().T
    X_val = pd.DataFrame(Xt, columns=grupos)
    X_orig = X_val.T.groupby(level=0).first().T

    imp = shap_agrupado.abs().mean().sort_values(ascending=False)
    imp_df = imp.rename("mean_abs_shap").reset_index().rename(columns={"index": "variable"})
    imp_df.to_csv(REPORTS / "importancia_shap.csv", index=False)

    # Beeswarm
    fig = plt.figure(figsize=(8.2, 6.0))
    shap.summary_plot(shap_agrupado[imp.index[:15]].values, X_orig[imp.index[:15]].values,
                      feature_names=list(imp.index[:15]), show=False, max_display=15)
    plt.title("SHAP — variables más influyentes en el riesgo de pobreza (prueba 2025)", fontsize=11)
    plt.tight_layout()
    fig.savefig(ruta_prefijo.with_name("shap_summary.png"), bbox_inches="tight", dpi=130)
    plt.close(fig)

    # Importancia media |SHAP|
    fig, ax = plt.subplots(figsize=(7.8, 6.0))
    top = imp.head(15).sort_values()
    ax.barh(top.index, top.values, color="#2563eb")
    ax.set(title="Importancia SHAP media (15 variables principales)", xlabel="|SHAP| medio (log-odds)")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(ruta_prefijo.with_name("shap_importancia.png"), bbox_inches="tight")
    plt.close(fig)

    # Dependencia de la variable numérica más importante
    numericas_top = [v for v in imp.index if v not in categoricas][:1]
    if numericas_top:
        var = numericas_top[0]
        fig, ax = plt.subplots(figsize=(6.4, 4.4))
        ax.scatter(X_orig[var].values, shap_agrupado[var].values, s=8, alpha=0.35, color="#1d4ed8")
        ax.axhline(0, color="k", lw=0.8, ls="--")
        ax.set(title=f"Dependencia SHAP — {var}", xlabel=var, ylabel="Contribución al log-odds")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(ruta_prefijo.with_name("shap_dependencia.png"), bbox_inches="tight")
        plt.close(fig)
    return imp_df


def main() -> None:
    t0 = time.time()
    FIG.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    df, numericas, categoricas = cargar_datos()
    features = numericas + categoricas

    train = df[df["anio"].isin([2022, 2023])].copy()
    val = df[df["anio"].eq(2024)].copy()
    test = df[df["anio"].eq(2025)].copy()
    print(f"Train {len(train):,} | Validación {len(val):,} | Prueba {len(test):,}", flush=True)

    Xtr, ytr, wtr = train[features], train["pobre"].values, train["peso_persona"].values
    Xva, yva, wva = val[features], val["pobre"].values, val["peso_persona"].values
    Xte, yte, wte = test[features], test["pobre"].values, test["peso_persona"].values

    # ---------- Modelos ----------
    resultados = {}
    candidatos = {}

    print("Entrenando regresión logística...", flush=True)
    for C in [0.1, 1.0, 10.0]:
        pipe = Pipeline([
            ("pre", construir_preprocesador(numericas, categoricas)),
            ("model", LogisticRegression(max_iter=3000, C=C, solver="lbfgs")),
        ])
        pipe.fit(Xtr, ytr, model__sample_weight=wtr)
        p_va = pipe.predict_proba(Xva)[:, 1]
        auc_va = roc_auc_score(yva, p_va, sample_weight=wva)
        candidatos[f"Logística (C={C})"] = (auc_va, pipe)
    mejor = max((k for k in candidatos if k.startswith("Logística")), key=lambda k: candidatos[k][0])
    resultados["Logística"] = candidatos[mejor][1]
    print(f"  Mejor logística: {mejor}", flush=True)

    print("Entrenando Random Forest...", flush=True)
    rf = Pipeline([
        ("pre", construir_preprocesador(numericas, categoricas)),
        ("model", RandomForestClassifier(
            n_estimators=250, min_samples_leaf=25, max_features="sqrt",
            n_jobs=-1, random_state=SEED, class_weight=None,
        )),
    ])
    rf.fit(Xtr, ytr, model__sample_weight=wtr)
    resultados["Random Forest"] = rf

    print("Entrenando LightGBM...", flush=True)
    configs = {
        "A": dict(n_estimators=450, learning_rate=0.03, num_leaves=31, min_child_samples=50, subsample=0.8, colsample_bytree=0.8),
        "B": dict(n_estimators=700, learning_rate=0.02, num_leaves=63, min_child_samples=30, subsample=0.8, colsample_bytree=0.7),
        "C": dict(n_estimators=500, learning_rate=0.04, num_leaves=15, min_child_samples=80, subsample=0.9, colsample_bytree=0.9),
    }
    best_cfg = None
    for nombre_cfg, cfg in configs.items():
        lgbm = Pipeline([
            ("pre", construir_preprocesador(numericas, categoricas)),
            ("model", lgb.LGBMClassifier(
                objective="binary", random_state=SEED, n_jobs=-1, verbose=-1,
                reg_lambda=1.0, **cfg,
            )),
        ])
        lgbm.fit(Xtr, ytr, model__sample_weight=wtr)
        p_va = lgbm.predict_proba(Xva)[:, 1]
        auc_va = roc_auc_score(yva, p_va, sample_weight=wva)
        print(f"  LightGBM {nombre_cfg}: AUC val {auc_va:.4f}", flush=True)
        candidatos[f"LightGBM {nombre_cfg}"] = (auc_va, lgbm)
    mejor_lgb = max((k for k in candidatos if k.startswith("LightGBM")), key=lambda k: candidatos[k][0])
    resultados["LightGBM"] = candidatos[mejor_lgb][1]
    print(f"  Mejor LightGBM: {mejor_lgb}", flush=True)

    # ---------- Predicciones y métricas ----------
    preds_va, preds_te = {}, {}
    for nombre, modelo in resultados.items():
        preds_va[nombre] = modelo.predict_proba(Xva)[:, 1]
        preds_te[nombre] = modelo.predict_proba(Xte)[:, 1]

    # Calibración isotónica del mejor modelo (por AUC en validación) usando 2024
    mejor_nombre = max(resultados, key=lambda n: roc_auc_score(yva, preds_va[n], sample_weight=wva))
    from sklearn.isotonic import IsotonicRegression
    iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip")
    iso.fit(preds_va[mejor_nombre], yva, sample_weight=wva)
    preds_te_cal = dict(preds_te)
    preds_va_cal = dict(preds_va)
    preds_te_cal[mejor_nombre + " calibrado"] = iso.predict(preds_te[mejor_nombre])
    preds_va_cal[mejor_nombre + " calibrado"] = iso.predict(preds_va[mejor_nombre])

    # Umbral F1 óptimo en validación para la mejor versión calibrada
    umbral_opt = umbral_f1(yva, preds_va_cal[mejor_nombre + " calibrado"], wva)

    filas = []
    for nombre, modelo in resultados.items():
        p = preds_te[nombre]
        m = metricas(yte, p, wte)
        m_sin = metricas(yte, p, None)
        filas.append({
            "modelo": nombre, "version": "base", "umbral": 0.5,
            **{k: v for k, v in m.items()},
            "auc_sin_pesos": m_sin["auc"], "brier_sin_pesos": m_sin["brier"],
            "auc_validacion_2024": roc_auc_score(yva, preds_va[nombre], sample_weight=wva),
        })
    # versión calibrada
    p_cal = preds_te_cal[mejor_nombre + " calibrado"]
    m_cal = metricas(yte, p_cal, wte)
    m_cal_sin = metricas(yte, p_cal, None)
    filas.append({
        "modelo": mejor_nombre, "version": "isotónica", "umbral": 0.5,
        **{k: v for k, v in m_cal.items()},
        "auc_sin_pesos": m_cal_sin["auc"], "brier_sin_pesos": m_cal_sin["brier"],
        "auc_validacion_2024": roc_auc_score(yva, preds_va_cal[mejor_nombre + " calibrado"], sample_weight=wva),
    })
    m_opt = metricas(yte, p_cal, wte, umbral=umbral_opt)
    filas.append({
        "modelo": mejor_nombre, "version": f"isotónica + umbral F1 ({umbral_opt:.2f})", "umbral": umbral_opt,
        **{k: v for k, v in m_opt.items()},
        "auc_sin_pesos": m_cal_sin["auc"], "brier_sin_pesos": m_cal_sin["brier"],
        "auc_validacion_2024": roc_auc_score(yva, preds_va_cal[mejor_nombre + " calibrado"], sample_weight=wva),
    })
    metricas_df = pd.DataFrame(filas)
    metricas_df.to_csv(REPORTS / "metricas_modelos.csv", index=False)
    print("\n", metricas_df[["modelo", "version", "auc", "pr_auc", "brier", "log_loss", "f1", "tasa_predicha_pct", "tasa_observada_pct"]].round(4).to_string(index=False), flush=True)

    # Métricas por año (modelo final calibrado) y sin pesos
    filas_anio = []
    for anio in sorted(df["anio"].unique()):
        sub = df[df["anio"].eq(anio)]
        Xs = sub[features]
        for nombre, modelo in resultados.items():
            p = modelo.predict_proba(Xs)[:, 1]
            if nombre == mejor_nombre:
                p = iso.predict(p)
            m = metricas(sub["pobre"].values, p, sub["peso_persona"].values)
            filas_anio.append({"anio": int(anio), "modelo": nombre, **m})
    pd.DataFrame(filas_anio).to_csv(REPORTS / "metricas_anuales.csv", index=False)

    # Guardar modelos y calibrador antes de las figuras (robustez ante fallos posteriores)
    for nombre, modelo in resultados.items():
        slug = nombre.lower().replace(" ", "_")
        joblib.dump(modelo, MODELS / f"{slug}.joblib")
    joblib.dump({"modelo": mejor_nombre, "isotonic": iso, "umbral_f1": umbral_opt,
                 "features": features, "numericas": numericas, "categoricas": categoricas},
                MODELS / "calibracion.joblib")

    # ---------- Figuras ----------
    curvas_roc(yte, preds_te, wte, FIG / "03_curva_roc.png")
    preds_cal_plot = {**{n: p for n, p in preds_te.items()},
                      f"{mejor_nombre} isotónica": preds_te_cal[mejor_nombre + " calibrado"]}
    grafico_calibracion(yte, preds_cal_plot, wte, FIG / "04_calibracion.png")

    # ---------- Subgrupos (prueba 2025, modelo final calibrado) ----------
    test_eval = test.copy()
    test_eval["prob"] = p_cal
    filas_sub = []
    for col, etiqueta in [("dominio", "Dominio"), ("area_rural", "Área rural")]:
        for valor, g in test_eval.groupby(col):
            nombre = f"{etiqueta}: {int(valor)}" if col == "dominio" else ("Rural" if valor == 1 else "Urbano")
            item = {
                "grupo": col, "subgrupo": nombre, "n_hogares": len(g),
                "pobreza_observada_pct": 100 * np.average(g["pobre"], weights=g["peso_persona"]),
                "probabilidad_media_pct": 100 * np.average(g["prob"], weights=g["peso_persona"]),
            }
            if g["pobre"].nunique() == 2:
                item["auc"] = roc_auc_score(g["pobre"], g["prob"], sample_weight=g["peso_persona"])
                item["brier"] = brier_score_loss(g["pobre"], g["prob"], sample_weight=g["peso_persona"])
            else:
                item["auc"] = np.nan
                item["brier"] = brier_score_loss(g["pobre"], g["prob"], sample_weight=g["peso_persona"])
            filas_sub.append(item)
    sub_df = pd.DataFrame(filas_sub)
    sub_df.to_csv(REPORTS / "subgrupos.csv", index=False)

    dom = sub_df[sub_df["grupo"].eq("dominio")].sort_values("pobreza_observada_pct")
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    x = np.arange(len(dom))
    ax.bar(x - 0.2, dom["pobreza_observada_pct"], width=0.4, label="Pobreza observada", color="#1d4ed8")
    ax.bar(x + 0.2, dom["probabilidad_media_pct"], width=0.4, label="Probabilidad media predicha", color="#93c5fd")
    ax.set_xticks(x, dom["subgrupo"].str.replace("Dominio: ", ""), rotation=25, ha="right")
    ax.set_ylabel("% de personas pobres")
    ax.set_title("Pobreza observada vs. predicha por dominio — ENAHO 2025")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "07_subgrupos.png", bbox_inches="tight")
    plt.close(fig)

    # Deciles de riesgo
    test_eval["decil"] = pd.qcut(test_eval["prob"].rank(method="first"), 10, labels=False) + 1
    dec = test_eval.groupby("decil").apply(
        lambda g: pd.Series({
            "prob_media_pct": 100 * np.average(g["prob"], weights=g["peso_persona"]),
            "pobreza_observada_pct": 100 * np.average(g["pobre"], weights=g["peso_persona"]),
            "n_hogares": len(g),
        }), include_groups=False,
    ).reset_index()
    dec.to_csv(REPORTS / "deciles_riesgo.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    ax.plot(dec["decil"], dec["pobreza_observada_pct"], "o-", color="#1d4ed8", lw=2, label="Pobreza observada")
    ax.plot(dec["decil"], dec["prob_media_pct"], "s--", color="#64748b", lw=1.6, label="Probabilidad media")
    ax.set(title="Poder de discriminación por decil de riesgo — ENAHO 2025", xlabel="Decil de riesgo (1 = menor riesgo)", ylabel="% de personas pobres")
    ax.set_xticks(range(1, len(dec) + 1))
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "08_deciles_riesgo.png", bbox_inches="tight")
    plt.close(fig)

    # ---------- SHAP (muestra de prueba 2025) ----------
    print("Calculando SHAP...", flush=True)
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(test), size=min(2500, len(test)), replace=False)
    imp_df = calcular_shap(resultados["LightGBM"], test.iloc[idx][features], categoricas, FIG / "05")

    # ---------- Guardar modelos y resumen ----------
    for nombre, modelo in resultados.items():
        slug = nombre.lower().replace(" ", "_")
        joblib.dump(modelo, MODELS / f"{slug}.joblib")
    joblib.dump({"modelo": mejor_nombre, "isotonic": iso, "umbral_f1": umbral_opt,
                 "features": features, "numericas": numericas, "categoricas": categoricas},
                MODELS / "calibracion.joblib")

    resumen = {
        "mejor_modelo": mejor_nombre,
        "mejor_config_logistica": mejor,
        "mejor_config_lightgbm": mejor_lgb,
        "umbral_f1": umbral_opt,
        "n_train": int(len(train)), "n_validacion": int(len(val)), "n_prueba": int(len(test)),
        "metricas_prueba_2025": metricas_df.to_dict(orient="records"),
        "top_shap": imp_df.head(15).to_dict(orient="records"),
        "tiempo_segundos": round(time.time() - t0, 1),
    }
    (REPORTS / "resumen_modelos.json").write_text(json.dumps(resumen, ensure_ascii=False, indent=2, default=float))
    print(f"Listo en {resumen['tiempo_segundos']} s", flush=True)


if __name__ == "__main__":
    main()
