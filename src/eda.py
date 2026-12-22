"""Análisis exploratorio con pesos muestrales (ENAHO 2022–2025).

Genera tablas y figuras en reports/ y reports/figuras/.
Uso: python -m src.eda
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
FIG = REPORTS / "figuras"
DOMINIOS = {
    1: "Costa norte", 2: "Costa centro", 3: "Costa sur", 4: "Sierra norte",
    5: "Sierra centro", 6: "Sierra sur", 7: "Selva", 8: "Lima Metropolitana",
}
plt.rcParams.update({"figure.dpi": 130, "font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold"})


def _wavg(g: pd.DataFrame, col: str) -> float:
    return float(100 * np.average(g[col], weights=g["peso_persona"]))


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(PROCESSED / "enaho_hogares.parquet")
    meta = json.loads((PROCESSED / "features.json").read_text())
    numericas = meta["features_numericas"]
    categoricas = meta["features_categoricas"]

    # 1. Evolución anual (ponderada por personas) y validación con cifras oficiales
    evo = df.groupby("anio").apply(
        lambda g: pd.Series({
            "n_hogares": len(g),
            "pobreza_pct": _wavg(g, "pobre"),
            "pobreza_extrema_pct": _wavg(g, "pobre_extremo"),
            "vulnerable_pct": _wavg(g, "vulnerable"),
            "ingreso_medio_hogar": float(np.average(g["ingreso_hogar"], weights=g["peso_hogar"])),
            "gasto_medio_hogar": float(np.average(g["gasto_hogar"], weights=g["peso_hogar"])),
        }), include_groups=False,
    ).reset_index()
    oficial = pd.read_csv(PROCESSED / "validacion_ponderacion.csv")[["anio", "pobreza_oficial_pct"]]
    evo = evo.merge(oficial, on="anio", how="left")
    evo.to_csv(REPORTS / "eda_evolucion.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    ax.plot(evo["anio"], evo["pobreza_pct"], "o-", color="#1d4ed8", lw=2.4, label="Pobreza monetaria (estimada)")
    ax.plot(evo["anio"], evo["pobreza_oficial_pct"], "s", color="#f97316", ms=8, label="Pobreza oficial INEI")
    ax.plot(evo["anio"], evo["vulnerable_pct"], "^-", color="#0ea5e9", lw=1.6, label="Vulnerables (no pobres)")
    ax.plot(evo["anio"], evo["pobreza_extrema_pct"], "v-", color="#dc2626", lw=1.6, label="Pobreza extrema")
    ax.set(title="Evolución de la pobreza monetaria en el Perú, 2022–2025", xlabel="Año", ylabel="% de personas")
    ax.set_xticks(evo["anio"])
    ax.set_ylim(0, 36)
    for x, y in zip(evo["anio"], evo["pobreza_pct"]):
        ax.annotate(f"{y:.1f}%", (x, y), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8.5, color="#1d4ed8")
    ax.legend(frameon=False, fontsize=8.5, ncol=2)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "01_pobreza_evolucion.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Pobreza por dominio geográfico (2025) y área
    d25 = df[df["anio"].eq(2025)].copy()
    dom = d25.groupby("dominio").apply(
        lambda g: pd.Series({"pobreza_pct": _wavg(g, "pobre"), "n_hogares": len(g)}), include_groups=False
    ).reset_index()
    dom["dominio_nombre"] = dom["dominio"].map(DOMINIOS)
    dom = dom.sort_values("pobreza_pct")
    dom.to_csv(REPORTS / "eda_dominio_2025.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.barh(dom["dominio_nombre"], dom["pobreza_pct"], color="#1d4ed8")
    for y, v in enumerate(dom["pobreza_pct"]):
        ax.text(v + 0.4, y, f"{v:.1f}%", va="center", fontsize=8.5)
    ax.set(title="Pobreza monetaria por dominio geográfico — ENAHO 2025", xlabel="% de personas", xlim=(0, dom["pobreza_pct"].max() * 1.18))
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "02_pobreza_dominio.png", bbox_inches="tight")
    plt.close(fig)

    area = d25.assign(area=np.where(d25["area_rural"].eq(1), "Rural", "Urbana")).groupby("area").apply(
        lambda g: pd.Series({"pobreza_pct": _wavg(g, "pobre"), "n_hogares": len(g)}), include_groups=False
    ).reset_index()
    area.to_csv(REPORTS / "eda_area_2025.csv", index=False)

    # 3. Pobreza según educación del jefe/a (2025)
    edu = d25.groupby("edu_jefe").apply(
        lambda g: pd.Series({"pobreza_pct": _wavg(g, "pobre"), "n_hogares": len(g)}), include_groups=False
    ).reset_index()
    edu.to_csv(REPORTS / "eda_educacion_jefe_2025.csv", index=False)
    etiquetas = {1: "Sin nivel", 2: "Inicial", 3: "Prim. incompleta", 4: "Prim. completa",
                 5: "Sec. incompleta", 6: "Sec. completa", 7: "Sup. no univ. inc.", 8: "Sup. no univ. comp.",
                 9: "Sup. univ. inc.", 10: "Sup. univ. comp.", 11: "Posgrado", 12: "Básica especial"}
    edu["etiqueta"] = edu["edu_jefe"].map(etiquetas).fillna("Otro")
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    ax.bar(edu["etiqueta"], edu["pobreza_pct"], color="#2563eb")
    ax.set(title="Pobreza según máximo nivel educativo del jefe/a — ENAHO 2025", xlabel="", ylabel="% de personas")
    ax.tick_params(axis="x", rotation=35, labelsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "09_pobreza_educacion_jefe.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Correlaciones ponderadas con pobreza (variables numéricas)
    X = d25[numericas].copy()
    X = X.fillna(X.median(numeric_only=True)).to_numpy(dtype=float)
    y = d25["pobre"].to_numpy(dtype=float)
    w = d25["peso_persona"].to_numpy(dtype=float)
    w = w / w.sum()
    mx = (X * w[:, None]).sum(axis=0)
    my = float((y * w).sum())
    cov = ((X - mx) * w[:, None] * (y - my)[:, None]).sum(axis=0)
    sx = np.sqrt(((X - mx) ** 2 * w[:, None]).sum(axis=0))
    sy = float(np.sqrt(((y - my) ** 2 * w).sum()))
    corr = pd.Series(cov / (sx * sy), index=numericas).sort_values()
    corr.rename("correlacion_ponderada").rename_axis("variable").to_csv(REPORTS / "eda_correlaciones.csv")
    print(evo.round(2).to_string(index=False))
    print("\nCorrelaciones con pobreza (2025):")
    print(corr.round(3).to_string())
    print(f"\nFiguras en {FIG}")


if __name__ == "__main__":
    main()
