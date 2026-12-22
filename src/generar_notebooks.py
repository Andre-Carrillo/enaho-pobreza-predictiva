"""Crea y ejecuta los notebooks narrativos del proyecto (01 EDA, 02 modelos, 03 evaluación)."""
from __future__ import annotations

from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent
NB_DIR = ROOT / "notebooks"
KERNEL = "enaho"


def _nb(celdas: list[tuple[str, str]], ruta: Path) -> None:
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "ENAHO (Python 3.12)", "language": "python", "name": KERNEL}
    for tipo, fuente in celdas:
        if tipo == "md":
            nb.cells.append(nbformat.v4.new_markdown_cell(fuente.strip()))
        else:
            nb.cells.append(nbformat.v4.new_code_cell(fuente.strip()))
    NotebookClient(nb, timeout=900, kernel_name=KERNEL, resources={"metadata": {"path": str(ROOT)}}).execute()
    nbformat.write(nb, ruta)
    print(f"Notebook ejecutado: {ruta}")


def main() -> None:
    NB_DIR.mkdir(exist_ok=True)

    # ---------- 01 EDA ----------
    _nb([
        ("md", "# 01 · Análisis exploratorio — ENAHO 2022–2025\n\n"
               "Objetivo: revisar la calidad de la integración de módulos, validar que la ponderación reproduce las cifras oficiales del INEI y explorar los patrones de pobreza antes del modelado."),
        ("code", "import json\nimport pandas as pd\nimport numpy as np\nfrom IPython.display import Image, display\n\n"
                 "df = pd.read_parquet('data/processed/enaho_hogares.parquet')\n"
                 "print('Hogares:', f'{len(df):,}', '| Columnas:', df.shape[1])\n"
                 "print('Años:', sorted(df.anio.unique()))\n"
                 "display(pd.read_csv('data/processed/validacion_ponderacion.csv').round(3))"),
        ("md", "## Evolución de la pobreza monetaria\n\n"
               "La estimación con `peso_persona = factor07 × mieperho` replica las cifras oficiales del INEI (diferencia ≤ 0.05 pp)."),
        ("code", "evo = pd.read_csv('reports/eda_evolucion.csv')\ndisplay(evo.round(2))\ndisplay(Image('reports/figuras/01_pobreza_evolucion.png', width=760))"),
        ("md", "## Brecha territorial (2025)"),
        ("code", "dom = pd.read_csv('reports/eda_dominio_2025.csv').sort_values('pobreza_pct', ascending=False)\ndisplay(dom[['dominio_nombre','pobreza_pct','n_hogares']].round(2))\ndisplay(Image('reports/figuras/02_pobreza_dominio.png', width=760))\narea = pd.read_csv('reports/eda_area_2025.csv')\ndisplay(area.round(2))"),
        ("md", "## Educación del jefe/a y correlaciones con pobreza"),
        ("code", "edu = pd.read_csv('reports/eda_educacion_jefe_2025.csv')\ndisplay(edu[['edu_jefe','pobreza_pct','n_hogares']].round(2))\ndisplay(Image('reports/figuras/09_pobreza_educacion_jefe.png', width=760))\ncorr = pd.read_csv('reports/eda_correlaciones.csv').sort_values('correlacion_ponderada', key=lambda s: s.abs(), ascending=False)\ndisplay(corr.head(15).round(3))"),
        ("md", "## Hallazgos\n\n"
               "- La pobreza cayó de 29.0% (2023) a 25.7% (2025); la pobreza extrema afecta al 4.7% y un 32.8% adicional es vulnerable no pobre.\n"
               "- La pobreza rural (35.5%) supera ampliamente a la urbana (23.4%) y se concentra en Sierra norte, Sierra centro y Selva.\n"
               "- Menor educación del jefe/a, vivienda precaria, mayor tamaño del hogar y dependencia demográfica se asocian a mayor pobreza.\n"
               "- La cobertura de seguro es alta (SIS), por lo que su poder discriminante es limitado; el empleo importa más por calidad que por cantidad."),
    ], NB_DIR / "01_eda.ipynb")

    # ---------- 02 Modelos ----------
    _nb([
        ("md", "# 02 · Modelos — regresión logística, Random Forest y LightGBM\n\n"
               "El entrenamiento reproducible está en `src/entrenar_modelos.py`; este notebook presenta el diseño, las métricas y las curvas generadas."),
        ("code", "import json\nimport pandas as pd\nfrom IPython.display import Image, display\n\n"
                 "res = json.loads(open('reports/resumen_modelos.json').read())\n"
                 "print('Train:', res['n_train'], '| Validación:', res['n_validacion'], '| Prueba:', res['n_prueba'])\n"
                 "print('Mejor modelo:', res['mejor_modelo'], '|', res['mejor_config_lightgbm'], '| umbral F1:', round(res['umbral_f1'], 2))\n"
                 "display(pd.read_csv('reports/metricas_modelos.csv').round(3))"),
        ("md", "## Esquema de validación y preprocesamiento\n\n"
               "- **Entrenamiento:** ENAHO 2022–2023 (68,099 hogares), pesos `factor07 × mieperho`.\n"
               "- **Validación / calibración:** ENAHO 2024 (33,691 hogares): selección de C, configuración LightGBM, calibración isotónica y umbral F1.\n"
               "- **Prueba:** ENAHO 2025 (33,702 hogares), solo una evaluación final.\n"
               "- **Anti-fuga:** sin ingreso, gasto, líneas de pobreza ni estrato socioeconómico como features."),
        ("code", 'from src.entrenar_modelos import cargar_datos\ndf, num, cat = cargar_datos()\nprint(f"{len(df):,} hogares | {len(num)} features numéricas | {len(cat)} categóricas")'),
        ("md", "## Curvas ROC, precisión–recall y calibración (prueba 2025)\n\n"
               "LightGBM gana en AUC y PR-AUC; la regresión logística es un baseline fuerte e interpretable. El LightGBM base ya está bien calibrado en media; la isotónica ajustada en 2024 mantiene el Brier (~0.136) y mejora el F1 al umbral 0.5 al acercar la tasa de positivos a la prevalencia observada."),
        ("code", "display(Image('reports/figuras/03_curva_roc.png', width=900))\ndisplay(Image('reports/figuras/04_calibracion.png', width=560))"),
        ("code", "anual = pd.read_csv('reports/metricas_anuales.csv')\ndisplay(anual.pivot(index='anio', columns='modelo', values=['auc','brier']).round(3))"),
        ("md", "## Conclusiones del modelado\n\n"
               "- El gradiente no lineal aporta una mejora moderada sobre la logística (AUC ~0.839 vs 0.831); la mayor parte de la señal es aditiva.\n"
               "- Random Forest queda rezagado, y su probabilidad media subestima la prevalencia; por eso se calibra el mejor modelo.\n"
               "- El desempeño se mantiene estable alrededor de AUC 0.83–0.84 entre años, lo que sugiere buena generalización temporal."),
    ], NB_DIR / "02_modelos.ipynb")

    # ---------- 03 Evaluación ----------
    _nb([
        ("md", "# 03 · Evaluación — subgrupos, deciles de riesgo e interpretabilidad SHAP"),
        ("code", "import pandas as pd\nfrom IPython.display import Image, display\n\n"
                 "sub = pd.read_csv('reports/subgrupos.csv')\ndisplay(sub.round(3))\ndisplay(Image('reports/figuras/07_subgrupos.png', width=760))"),
        ("code", "dec = pd.read_csv('reports/deciles_riesgo.csv')\ndisplay(dec.round(2))\ndisplay(Image('reports/figuras/08_deciles_riesgo.png', width=760))"),
        ("md", "## Interpretabilidad con SHAP\n\n"
               "Los valores SHAP se calcularon sobre 2,500 hogares del holdout 2025 usando TreeExplainer de LightGBM y se agregaron por variable original (sumando las columnas one-hot)."),
        ("code", "imp = pd.read_csv('reports/importancia_shap.csv')\ndisplay(imp.head(15).round(4))\ndisplay(Image('reports/figuras/shap_summary.png', width=780))\ndisplay(Image('reports/figuras/shap_importancia.png', width=700))"),
        ("md", "## Lectura de resultados\n\n"
               "- Las variables con mayor contribución son el dominio geográfico, la educación del jefe/a, variables de vivienda (materiales, servicios) y demografía (tamaño, dependencia).\n"
               "- El decil de mayor riesgo concentra una prevalencia de pobreza muy superior al promedio, lo que demuestra utilidad para priorización.\n"
               "- **Limitaciones:** los resultados son predictivos y no causales; existen nulos estructurales en matrícula y empleo del jefe; algunos dominios tienen pocos hogares y mayor error muestral.\n"
               "- **Siguientes pasos:** añadir registros administrativos/satelitales, calibrar por subgrupo y monitorear el modelo anualmente antes de un uso operativo."),
    ], NB_DIR / "03_evaluacion.ipynb")


if __name__ == "__main__":
    main()
