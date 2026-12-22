# Modelo predictivo de pobreza con microdatos ENAHO

**Grupo 2 — Ciencia de Datos / Estadística / IA**

Modelo de machine learning para estimar la probabilidad de **pobreza monetaria de hogares peruanos** con microdatos públicos de la ENAHO (INEI, 2022–2025). El proyecto integra seis módulos de la encuesta, respeta el diseño muestral con pesos de personas, valida temporalmente (entrena 2022–2023, calibra 2024, prueba 2025) y explica las predicciones con SHAP.

🌐 **Demo en vivo (GitHub Pages):** https://andre-carrillo.github.io/enaho-pobreza-predictiva/ · 📄 [Informe PDF](https://andre-carrillo.github.io/enaho-pobreza-predictiva/informe.pdf)

![Evolución de la pobreza](reports/figuras/01_pobreza_evolucion.png)

## Resultados principales

- **Validación de la ponderación:** `peso_persona = factor07 × mieperho` reproduce la pobreza oficial del INEI con diferencia ≤ 0.05 pp en los cuatro años (2022: 27.52% vs 27.5%; 2023: 29.05% vs 29.0%; 2024: 27.58% vs 27.6%; 2025: 25.67% vs 25.7%).
- **Muestra integrada:** **135,492 hogares** (2022–2025) y **60 features** de vivienda, servicios, demografía, educación, salud y empleo.
- **Desempeño en holdout 2025 (ponderado):**
  - **Logística:** AUC 0.831 · PR-AUC 0.619 · Brier 0.139
  - **Random Forest:** AUC 0.821 · PR-AUC 0.602 · Brier 0.144
  - **LightGBM:** **AUC 0.839** · **PR-AUC 0.641** · **Brier 0.136**
- **Calibración y umbral:** el LightGBM base ya está bien calibrado en media (25.9% vs 25.7% observado). La isotónica ajustada en 2024 mantiene el Brier (0.136) y mejora el F1 al umbral 0.5 de 0.550 a 0.566; con el umbral F1 óptimo de validación (0.32), el F1 en 2025 sube a **0.614**.
- **Brecha territorial:** pobreza rural 35.5% vs urbana 23.4% (2025); Sierra norte 40.2%, Sierra centro 29.0%, Selva 27.3%, Lima Metropolitana 27.3%, Costa centro 13.6%.
- **Poder de priorización:** el decil de mayor riesgo concentra **66.9%** de pobreza observada frente a **0.1%** en el decil de menor riesgo.
- **SHAP:** las variables más influyentes son tamaño del hogar (`mieperho`), habitaciones por persona, educación promedio de adultos, tasa de empleo adulta, dominio geográfico, cable, hacinamiento y EsSalud.

## Entregables

| Entregable | Ubicación |
|---|---|
| Informe ejecutivo | [`reports/informe.pdf`](reports/informe.pdf) · [`reports/informe.md`](reports/informe.md) · [`reports/informe.html`](reports/informe.html) |
| Notebook EDA | [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb) |
| Notebook modelos | [`notebooks/02_modelos.ipynb`](notebooks/02_modelos.ipynb) |
| Notebook evaluación | [`notebooks/03_evaluacion.ipynb`](notebooks/03_evaluacion.ipynb) |
| Tablas de métricas | `reports/metricas_modelos.csv`, `metricas_anuales.csv`, `subgrupos.csv`, `deciles_riesgo.csv`, `calibracion.csv`, `importancia_shap.csv` |
| Figuras | `reports/figuras/` (evolución, dominio, ROC/PR, calibración, SHAP, subgrupos, deciles) |
| Modelos entrenados (locales, no versionados) | `models/logistica.joblib`, `random_forest.joblib`, `lightgbm.joblib`, `calibracion.joblib` |
| Documentación | [`docs/fuentes.md`](docs/fuentes.md), [`docs/metodologia.md`](docs/metodologia.md), [`docs/arquitectura.md`](docs/arquitectura.md), [`docs/diccionario_datos.md`](docs/diccionario_datos.md) |
| Plan del proyecto | [`PLAN.md`](PLAN.md) |

## Stack

Python 3.12 · pandas · NumPy · scikit-learn · LightGBM · SHAP · Matplotlib · joblib · nbclient · pytest.

## Metodología en breve

| Fase | Años | Hogares | Uso |
|---|---|---|---|
| Entrenamiento | 2022–2023 | 68,099 | Ajuste con `sample_weight = peso_persona` |
| Validación / calibración | 2024 | 33,691 | Selección de hiperparámetros, calibración isotónica, umbral F1 |
| Prueba (holdout) | 2025 | 33,702 | Evaluación única final |

- **Target:** `pobre = 1` si el hogar es pobre monetario (`pobreza` 1 o 2 en la sumaria).
- **Anti-fuga:** se excluyen ingreso, gasto, líneas de pobreza, variables de ingreso del módulo 05 y estrato socioeconómico.
- **Métricas ponderadas:** AUC, PR-AUC, Brier, log-loss, F1, exactitud; también se reporta AUC sin pesos para evidenciar el efecto del diseño muestral.
- **Interpretabilidad:** TreeSHAP sobre 2,500 hogares del holdout 2025, agregando las contribuciones one-hot a su variable original.

## Inicio rápido

```bash
# 1. Entorno
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# 2. Pipeline completo: descarga INEI -> integración -> EDA -> modelos -> informe
.venv/bin/python -m src.run_pipeline

# 3. Pruebas
.venv/bin/python -m pytest -q

# 4. Opcional: regenerar notebooks ejecutados (requiere kernel 'enaho')
.venv/bin/python -m ipykernel install --prefix "$PWD/.venv" --name enaho --display-name "ENAHO (Python 3.12)"
.venv/bin/python -m src.generar_notebooks
```

También hay atajos en `Makefile`: `make setup`, `make download`, `make pipeline`, `make test`, `make notebooks`.

> El pipeline completo tarda ~1–2 minutos en CPU (la descarga inicial de 24 módulos STATA puede tomar algunos minutos). Los datos crudos y procesados y los modelos `.joblib` no se versionan; se regeneran con los comandos anteriores.

## Estructura

```
enaho-pobreza-predictiva/
├── src/
│   ├── descargar_enaho.py     # descubre y descarga módulos ENAHO + manifiesto SHA-256
│   ├── preparar_datos.py      # integra módulos, construye features y valida ponderación
│   ├── eda.py                 # tablas y figuras ponderadas
│   ├── entrenar_modelos.py    # logística, RF, LightGBM, calibración, SHAP, subgrupos
│   ├── generar_informe.py     # informe MD / HTML / PDF
│   ├── generar_notebooks.py   # crea y ejecuta los notebooks
│   └── run_pipeline.py        # orquestador end-to-end
├── notebooks/                 # 01_eda, 02_modelos, 03_evaluacion (ejecutados)
├── docs/                      # fuentes, metodología, arquitectura, diccionario
├── reports/                   # informe, métricas y figuras
├── models/                    # modelos entrenados (ignorados por git)
├── data/                      # raw/interim/processed (ignorados por git)
├── tests/                     # pruebas de datos y anti-fuga
├── Makefile
├── requirements.txt
├── pytest.ini
└── README.md
```

## Calidad y pruebas

- `pytest -q` → **4 passed**: sin fuga de información, llaves únicas y target válido, ponderación reproduce pobreza oficial (≤ 0.3 pp), features presentes y en rango.
- Semilla fija (42), manifiesto de descarga con SHA-256, pipeline idempotente y notebooks ejecutados sin errores.
- Métricas guardadas en CSV/JSON para auditoría y reporte generado automáticamente.

## Limitaciones

- Modelo **predictivo, no causal**; las asociaciones y valores SHAP no miden efectos de políticas.
- No sustituye la medición oficial del INEI ni la ENAHO.
- Desempeño validado a un año (2025); cambios macro o metodológicos pueden degradarlo. Se recomienda monitoreo y reentrenamiento anual.
- Solo usa información ENAHO; integrar registros administrativos o datos geoespaciales podría mejorar la focalización.
- Algunos dominios tienen pocos hogares (mayor error muestral); no se hacen inferencias distritales.

## Autor

Julio Andre Carrillo Montero · [github.com/Andre-Carrillo](https://github.com/Andre-Carrillo)
