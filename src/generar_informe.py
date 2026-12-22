"""Genera el informe ejecutivo (Markdown, HTML y PDF) a partir de los resultados."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
PROCESSED = ROOT / "data" / "processed"

CSS = """
body { font-family: 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; color: #0f172a;
       max-width: 920px; margin: 0 auto; padding: 36px 44px; line-height: 1.55; font-size: 14.5px; }
h1 { color: #1e3a8a; font-size: 27px; margin-bottom: 4px; }
h2 { color: #1e3a8a; border-bottom: 2px solid #dbeafe; padding-bottom: 5px; margin-top: 32px; font-size: 19px; }
h3 { color: #1d4ed8; font-size: 15.5px; margin-top: 22px; }
.sub { color: #64748b; font-size: 14px; margin-top: 0; }
table { border-collapse: collapse; width: 100%; margin: 14px 0; font-size: 12.8px; }
th { background: #1e3a8a; color: white; padding: 7px 9px; text-align: left; }
td { padding: 6px 9px; border-bottom: 1px solid #e2e8f0; }
tr:nth-child(even) td { background: #f8fafc; }
img { max-width: 100%; display: block; margin: 14px auto; border: 1px solid #e2e8f0; border-radius: 6px; }
code { background: #f1f5f9; padding: 1px 5px; border-radius: 4px; font-size: 12.5px; }
blockquote { border-left: 4px solid #2563eb; background: #eff6ff; margin: 16px 0; padding: 10px 16px; }
.kpi { display: flex; gap: 12px; flex-wrap: wrap; margin: 18px 0; }
.kpi div { flex: 1 1 150px; background: #eff6ff; border: 1px solid #bfdbfe; border-radius: 8px; padding: 12px 14px; }
.kpi b { display: block; font-size: 21px; color: #1d4ed8; }
.kpi span { font-size: 12px; color: #475569; }
.footer { color: #64748b; font-size: 12px; margin-top: 30px; border-top: 1px solid #e2e8f0; padding-top: 10px; }
@media print { body { padding: 12px 16px; font-size: 12.5px; } h2 { page-break-after: avoid; } img { page-break-inside: avoid; } }
"""


def _tabla(df: pd.DataFrame, columnas: list[str], formatos: dict[str, str] | None = None) -> str:
    formatos = formatos or {}
    enc = "| " + " | ".join(columnas) + " |"
    sep = "|" + "|".join(["---"] * len(columnas)) + "|"
    filas = []
    for _, r in df.iterrows():
        celdas = []
        for c in columnas:
            v = r[c]
            if c in formatos and pd.notna(v):
                celdas.append(formatos[c].format(v))
            elif isinstance(v, float):
                celdas.append(f"{v:.3f}")
            else:
                celdas.append(str(v))
        filas.append("| " + " | ".join(celdas) + " |")
    return "\n".join([enc, sep] + filas)


def main() -> None:
    res = json.loads((REPORTS / "resumen_modelos.json").read_text())
    met = pd.read_csv(REPORTS / "metricas_modelos.csv")
    anual = pd.read_csv(REPORTS / "metricas_anuales.csv")
    sub = pd.read_csv(REPORTS / "subgrupos.csv")
    dec = pd.read_csv(REPORTS / "deciles_riesgo.csv")
    shap_imp = pd.read_csv(REPORTS / "importancia_shap.csv")
    evo = pd.read_csv(REPORTS / "eda_evolucion.csv")
    dom = pd.read_csv(REPORTS / "eda_dominio_2025.csv")
    area = pd.read_csv(REPORTS / "eda_area_2025.csv")
    corr_df = pd.read_csv(REPORTS / "eda_correlaciones.csv")
    if "variable" not in corr_df.columns:
        corr_df = corr_df.rename(columns={corr_df.columns[0]: "variable"})
    corr = corr_df.set_index("variable")["correlacion_ponderada"]

    mejor = res["mejor_modelo"]
    fila_mejor = met[(met["modelo"] == mejor) & (met["version"] == "base")].iloc[0]
    fila_cal = met[met["version"] == "isotónica"].iloc[0]
    fila_opt = met[met["version"].str.startswith("isotónica + umbral")].iloc[0]
    fila_log = met[met["modelo"] == "Logística"].iloc[0]
    fila_rf = met[met["modelo"] == "Random Forest"].iloc[0]
    umbral = res["umbral_f1"]

    tabla_modelos = _tabla(
        met,
        ["modelo", "version", "auc", "pr_auc", "brier", "log_loss", "f1", "tasa_predicha_pct", "tasa_observada_pct", "auc_sin_pesos"],
        {"auc": "{:.3f}", "pr_auc": "{:.3f}", "brier": "{:.3f}", "log_loss": "{:.3f}", "f1": "{:.3f}",
         "tasa_predicha_pct": "{:.1f}", "tasa_observada_pct": "{:.1f}", "auc_sin_pesos": "{:.3f}"},
    )
    tabla_evo = _tabla(
        evo, ["anio", "n_hogares", "pobreza_pct", "pobreza_oficial_pct", "pobreza_extrema_pct", "vulnerable_pct"],
        {"pobreza_pct": "{:.2f}", "pobreza_oficial_pct": "{:.1f}", "pobreza_extrema_pct": "{:.2f}", "vulnerable_pct": "{:.2f}", "n_hogares": "{:,.0f}"},
    )
    tabla_dom = _tabla(
        dom.sort_values("pobreza_pct", ascending=False), ["dominio_nombre", "pobreza_pct", "n_hogares"],
        {"pobreza_pct": "{:.1f}", "n_hogares": "{:,.0f}"},
    )
    anual_piv = anual.pivot(index="anio", columns="modelo", values="auc").reset_index()
    tabla_anual = _tabla(anual_piv, list(anual_piv.columns), {c: "{:.3f}" for c in anual_piv.columns if c != "anio"})
    sub_dom = sub[sub["grupo"] == "dominio"]
    tabla_sub = _tabla(
        sub_dom, ["subgrupo", "n_hogares", "pobreza_observada_pct", "probabilidad_media_pct", "auc", "brier"],
        {"pobreza_observada_pct": "{:.1f}", "probabilidad_media_pct": "{:.1f}", "auc": "{:.3f}", "brier": "{:.3f}", "n_hogares": "{:,.0f}"},
    )
    tabla_dec = _tabla(
        dec, ["decil", "n_hogares", "prob_media_pct", "pobreza_observada_pct"],
        {"prob_media_pct": "{:.1f}", "pobreza_observada_pct": "{:.1f}", "n_hogares": "{:,.0f}"},
    )

    top10 = shap_imp.head(10).copy()
    direcciones = []
    for v in top10["variable"]:
        if v in corr.index:
            c = corr[v]
            direcciones.append("mayor valor → mayor pobreza" if c > 0 else "mayor valor → menor pobreza")
        else:
            direcciones.append("variable categórica (ver figura SHAP)")
    top10["direccion"] = direcciones
    tabla_shap = _tabla(top10, ["variable", "mean_abs_shap", "direccion"], {"mean_abs_shap": "{:.4f}"})

    pct_dec10 = dec.iloc[-1]["pobreza_observada_pct"]
    pct_dec1 = dec.iloc[0]["pobreza_observada_pct"]
    rural = area.loc[area["area"] == "Rural", "pobreza_pct"].iloc[0]
    urbana = area.loc[area["area"] == "Urbana", "pobreza_pct"].iloc[0]

    md = f"""# Modelo predictivo de pobreza con microdatos ENAHO

<p class="sub">Grupo 2 — Ciencia de Datos / Estadística / IA · Julio Andre Carrillo Montero · Datos: INEI — ENAHO 2022–2025</p>

<p><a href="informe.pdf"><strong>📄 Descargar informe en PDF</strong></a> · <a href="https://github.com/Andre-Carrillo/enaho-pobreza-predictiva">Repositorio en GitHub</a></p>

## Resumen ejecutivo

Se construyó un modelo predictivo de pobreza monetaria de hogares peruanos con microdatos públicos de la ENAHO (2022–2025), integrando vivienda, demografía, educación, salud y empleo. El diseño respeta el diseño muestral (pesos de personas) y valida temporalmente: se entrena con 2022–2023, se calibra con 2024 y se evalúa en el holdout de 2025.

<div class="kpi">
<div><b>{fila_mejor['auc']:.3f}</b><span>AUC-ROC ponderada en 2025 ({mejor})</span></div>
<div><b>{fila_mejor['pr_auc']:.3f}</b><span>PR-AUC ponderada en 2025</span></div>
<div><b>{fila_mejor['brier']:.3f}</b><span>Brier score (base)</span></div>
<div><b>{rural:.1f}% vs {urbana:.1f}%</b><span>Pobreza rural vs urbana, 2025</span></div>
</div>

- **Validación de datos:** al ponderar por `factor07 × mieperho`, la ENAHO reproduce la pobreza oficial del INEI con diferencias ≤ 0.05 pp en los cuatro años (27.52% vs 27.5% en 2022; 25.67% vs 25.7% en 2025).
- **Desempeño:** {mejor} alcanza **AUC {fila_mejor['auc']:.3f}** y **PR-AUC {fila_mejor['pr_auc']:.3f}** en hogares no vistos de 2025. La regresión logística logra AUC {fila_log['auc']:.3f} y Random Forest {fila_rf['auc']:.3f}.
- **Calibración y umbral:** el LightGBM base ya está bien calibrado en media (probabilidad media 25.9% vs. 25.7% observado); la isotónica ajustada en 2024 deja el Brier prácticamente igual ({fila_mejor['brier']:.3f} → {fila_cal['brier']:.3f}) y mejora el F1 al umbral 0.5 de {fila_mejor['f1']:.3f} a {fila_cal['f1']:.3f} al elevar la tasa de positivos de 18.7% a 20.5%. Con el umbral que maximiza F1 en validación ({umbral:.2f}), el F1 en 2025 sube a {fila_opt['f1']:.3f} (tasa de positivos {fila_opt['tasa_predicha_pct']:.1f}% vs. observado {fila_opt['tasa_observada_pct']:.1f}%).
- **Mayor riesgo:** hogares rurales ({rural:.1f}%), Sierra norte, con jefe/a sin secundaria completa, viviendas con materiales precarios y mayor dependencia demográfica. El decil de mayor riesgo concentra **{pct_dec10:.1f}%** de pobreza observada frente a **{pct_dec1:.1f}%** en el decil de menor riesgo.
- **Interpretabilidad:** las variables más importantes según SHAP son {", ".join(top10["variable"].head(6))}.

> **Uso responsable:** el modelo estima riesgo de pobreza para priorización de programas o focalización analítica; no reemplaza la medición oficial del INEI ni establece relaciones causales.

## 1. Datos y target

Fuente: **INEI — ENAHO (Condiciones de Vida y Pobreza)**, portal de microdatos, periodo anual 2022–2025, módulos 01, 02, 03, 04, 05 y 34 (sumaria). Detalle en `docs/fuentes.md`.

- **Muestra integrada:** 135,492 hogares (34,213 en 2022; 33,886 en 2023; 33,691 en 2024; 33,702 en 2025).
- **Target:** `pobre = 1` si el hogar es pobre monetario (`pobreza` 1 o 2 en la sumaria). `pobre_extremo` y `vulnerable` se usan como descriptores.
- **Peso de personas:** `peso_persona = factor07 × mieperho`, necesario porque la pobreza es una tasa poblacional y no de hogares.
- **Exclusión anti-fuga:** no se usan ingreso (`inghog2d`), gasto (`gashog2d`), líneas de pobreza (`linea`, `lineav`), variables de ingreso del módulo 05 ni el estrato socioeconómico calculado (`estrsocial`).

### Validación de la ponderación contra cifras oficiales

{tabla_evo}

![Evolución de la pobreza](figuras/01_pobreza_evolucion.png)

**Lectura:** la pobreza monetaria bajó de 29.05% (2023) a 27.58% (2024) y 25.67% (2025); la pobreza extrema se ubicó en 4.65% y los vulnerables no pobres representan 32.75% de las personas en 2025. La réplica exacta de las cifras oficiales valida el target y el sistema de pesos.

## 2. Análisis exploratorio

- **Brecha territorial (2025):** la pobreza rural ({rural:.1f}%) casi duplica a la urbana ({urbana:.1f}%). Los dominios con mayor pobreza son Sierra norte, Sierra centro, Selva y Lima Metropolitana (por su peso poblacional) y los menores Costa centro, Costa sur y Costa norte.
- **Educación del jefe/a:** existe un gradiente marcado: hogares con jefe/a sin nivel o primaria incompleta concentran las tasas más altas, mientras que jefes con educación superior reducen sustancialmente la probabilidad.
- **Vivienda y servicios:** déficit de agua segura, desagüe, materiales adecuados y hacinamiento se asocian positivamente con pobreza.
- **Demografía:** hogares más grandes, con más menores de 14 años y mayor razón de dependencia tienen mayor riesgo; la tasa de empleo adulta por sí sola discrimina menos, lo que sugiere que importa la **calidad** del empleo (informalidad, sin contrato).

{tabla_dom}

![Pobreza por dominio](figuras/02_pobreza_dominio.png)

![Pobreza y educación del jefe](figuras/09_pobreza_educacion_jefe.png)

## 3. Metodología

| Fase | Años | Hogares | Uso |
|---|---|---|---|
| Entrenamiento | 2022–2023 | 68,099 | Ajuste de modelos con `sample_weight = peso_persona` |
| Validación / calibración | 2024 | 33,691 | Selección de configuración, calibración isotónica, umbral F1 |
| Prueba (holdout) | 2025 | 33,702 | Evaluación única final, sin ajustar nada |

**Features (60):** vivienda y servicios, demografía, educación, salud (seguro, SIS, EsSalud, enfermedad crónica), empleo (ocupación, contrato, horas) y contexto geográfico. Las categóricas se codifican con one-hot dentro de un pipeline ajustado solo con entrenamiento; los nulos se imputan por mediana/moda.

**Modelos comparados:** regresión logística (baseline interpretable), Random Forest y LightGBM (con selección moderada de configuración en 2024). El mejor modelo por AUC en validación se calibra con isotónica y se evalúa con y sin pesos, y al umbral 0.5 y al umbral que maximiza F1 en validación.

## 4. Resultados de los modelos (prueba 2025)

{tabla_modelos}

![Curvas ROC y precisión-recall](figuras/03_curva_roc.png)

![Curva de calibración](figuras/04_calibracion.png)

- **Ganancia no lineal:** LightGBM supera a la logística en AUC ({fila_mejor['auc']:.3f} vs {fila_log['auc']:.3f}) y PR-AUC ({fila_mejor['pr_auc']:.3f} vs {fila_log['pr_auc']:.3f}), pero la logística sigue siendo un baseline competitivo y muy interpretable.
- **Random Forest** queda por debajo de ambos ({fila_rf['auc']:.3f} de AUC), probablemente porque suaviza relaciones no lineales con `min_samples_leaf=25` y no aprovecha tan bien las interacciones.
- **Efecto de los pesos:** las métricas ponderadas difieren de las no ponderadas (AUC sin pesos: {fila_mejor['auc_sin_pesos']:.3f} vs ponderada: {fila_mejor['auc']:.3f}), lo que justifica reportar el diseño muestral.
- **Calibración:** la curva de confiabilidad muestra que el LightGBM base ya calibra bien en promedio (probabilidad media 25.9% vs. 25.7% observado). La isotónica ajustada en 2024 no reduce el Brier ({fila_mejor['brier']:.3f} → {fila_cal['brier']:.3f}) pero mejora el F1 al umbral 0.5 ({fila_mejor['f1']:.3f} → {fila_cal['f1']:.3f}); el umbral F1 de validación ({umbral:.2f}) eleva el F1 a {fila_opt['f1']:.3f} con una tasa de positivos del {fila_opt['tasa_predicha_pct']:.1f}%. La elección del umbral es una decisión de política (costo de falsos positivos vs. falsos negativos).

## 5. Estabilidad temporal y subgrupos

**AUC ponderada por año y modelo:**

{tabla_anual}

![Pobreza observada vs predicha por dominio](figuras/07_subgrupos.png)

{tabla_sub}

![Poder de discriminación por decil de riesgo](figuras/08_deciles_riesgo.png)

{tabla_dec}

El modelo ordena adecuadamente el riesgo: la pobreza observada pasa de {pct_dec1:.1f}% en el decil 1 a {pct_dec10:.1f}% en el decil 10. En dominios con pocos hogares (Costa sur, Costa centro) el AUC tiene mayor variabilidad; en Lima Metropolitana y Selva el modelo mantiene buen desempeño. La brecha entre pobreza observada y predicha en algunos dominios sugiere revisar la calibración por subgrupo antes de un uso operativo.

## 6. Interpretabilidad (SHAP)

{tabla_shap}

![Resumen SHAP](figuras/shap_summary.png)

![Importancia SHAP](figuras/shap_importancia.png)

La dirección de las variables numéricas coincide con la literatura y el EDA: mayores niveles educativos del jefe/a y de los adultos, vivienda con servicios adecuados y menor dependencia demográfica reducen el riesgo predicho; hogares con más niños, hacinamiento y déficit de servicios lo aumentan. La variable categórica con mayor contribución es el dominio geográfico, coherente con la brecha territorial.

## 7. Limitaciones

1. **Predictivo, no causal:** las contribuciones SHAP y coeficientes describen asociaciones; no cuantifican el efecto de una intervención.
2. **Medición oficial:** el target replica la metodología INEI (gasto vs. línea), pero el modelo no sustituye la encuesta ni la medición oficial.
3. **Dependencia temporal:** el desempeño se evalúa un año adelante; cambios macroeconómicos o metodológicos pueden degradarlo. Se recomienda monitoreo anual (PSI/calibración) y reentrenamiento.
4. **Cobertura de variables:** solo se usa ENAHO; integrar registros administrativos, geoespaciales o datos de programas sociales podría mejorar la focalización.
5. **Subgrupos pequeños:** los dominios con menos hogares tienen intervalos de confianza amplios; no se reportan inferencias a nivel distrital.
6. **Nulos estructurales:** variables laborales del jefe/a ausentes cuando no está ocupado y matrícula ausente en hogares sin niños de 6–17; se imputan dentro del pipeline.

## 8. Reproducibilidad

```bash
uv venv --python 3.12 .venv
uv pip install -r requirements.txt
python -m src.descargar_enaho --desde 2022 --hasta 2025
python -m src.run_pipeline                # prepara, EDA, entrena, calibra, genera informe
pytest -q                                  # 4 pruebas
```

- Semilla fija (42), versiones en `requirements.txt`, datos crudos con manifiesto SHA-256.
- Estructura: `src/` (pipeline), `notebooks/` (EDA, modelos, evaluación), `models/` (modelos y calibrador), `reports/` (informe, métricas y figuras), `docs/` (fuentes y metodología).
- Duración aproximada del entrenamiento completo: {res['tiempo_segundos']:.0f} segundos en CPU.

## 9. Referencias

- INEI. *Microdatos — Encuesta Nacional de Hogares (ENAHO)*. https://proyectos.inei.gob.pe/microdatos/
- INEI (2025). *Perú: Evolución de la Pobreza Monetaria 2015–2024*.
- INEI (2026). *Perú: Evolución de la Pobreza Monetaria 2016–2025*.
- Lundberg, S. & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions*. NeurIPS.

<p class="footer">Informe generado automáticamente por <code>src/generar_informe.py</code> a partir de los resultados del pipeline. Proyecto de portafolio — Grupo 2 Ciencia de Datos / Estadística / IA.</p>
"""
    (REPORTS / "informe.md").write_text(md)
    import markdown
    html = f"""<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Modelo predictivo de pobreza — ENAHO 2022–2025</title><style>{CSS}</style></head>
<body>{markdown.markdown(md, extensions=['tables', 'fenced_code', 'nl2br'])}</body></html>"""
    (REPORTS / "informe.html").write_text(html)

    # PDF vía Chromium headless (si está disponible)
    chromium = shutil.which("chromium") or shutil.which("chromium-browser") or shutil.which("google-chrome")
    pdf = REPORTS / "informe.pdf"
    if chromium:
        try:
            subprocess.run([
                chromium, "--headless=new", "--no-sandbox", "--disable-gpu",
                "--no-pdf-header-footer", f"--print-to-pdf={pdf}",
                (REPORTS / "informe.html").resolve().as_uri(),
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
        except Exception as e:
            print(f"No se pudo generar PDF con Chromium: {e}")
    print(f"Informe generado: {REPORTS / 'informe.md'} | {REPORTS / 'informe.html'} | {pdf}")


if __name__ == "__main__":
    main()
