> **Estado: v1 completada** — descarga, integración, EDA, modelos, calibración, SHAP, informe y notebooks implementados y verificados (ENAHO 2022–2025).

# Plan del proyecto — Modelo predictivo de pobreza con ENAHO

## 1. Objetivo
Estimar la probabilidad de pobreza/vulnerabilidad de hogares peruanos usando microdatos públicos de la ENAHO y comparar enfoques estadísticos y de machine learning con énfasis en rigor metodológico e interpretabilidad.

## 2. Preguntas de investigación
- ¿Qué variables socioeconómicas predicen mejor la pobreza/vulnerabilidad?
- ¿Gana un modelo no lineal frente a una regresión logística clásica?
- ¿Cómo cambia el desempeño al respetar pesos muestrales y validar por año?
- ¿Qué perfiles de hogar concentran mayor riesgo?

## 3. Datos y fuentes
- **INEI — ENAHO:** microdatos anuales (módulos de vivienda, características del hogar, educación, salud, empleo, ingresos y gastos). https://www.inei.gob.pe
- **Diccionario y sumaria:** documentar variable objetivo y factores de expansión.
- Descargar años seleccionados (p. ej. 2022–2024) y registrar en `docs/fuentes.md`.

## 4. Stack
Python (pandas/polars, scikit-learn, XGBoost/LightGBM, SHAP, matplotlib/seaborn), R/RStudio (si se opta por reporte en R), Quarto/LaTeX, Git.

## 5. Fases

| Fase | Actividades | Entregable | Criterio de aceptación |
|---|---|---|---|
| 0. Setup | Repo, entorno reproducible, descarga y diccionario | `requirements.txt`/`environment.yml`, `docs/fuentes.md` | Pipeline corre desde cero con instrucciones |
| 1. Preparación | Unir módulos, limpiar, tratar nulos, definir target y pesos | `src/preparar_datos.py`, dataset procesado | Documentación de decisiones y trazabilidad |
| 2. EDA | Distribuciones, pobreza por región, correlaciones, revisión de desbalance | Notebook `01_eda.ipynb` | Hallazgos con gráficos y pesos muestrales |
| 3. Modelado | Baseline logística, RF, XGBoost/LightGBM; tuning moderado | Notebook `02_modelos.ipynb` | Métricas reproducibles y comparación justa |
| 4. Evaluación | Validación por año/temporal, calibración, SHAP, análisis de subgrupos | Notebook `03_evaluacion.ipynb` + tablas | Métricas + interpretación clara |
| 5. Reporte | Memo de 3–4 páginas, presentación y publicación | `reports/informe.pdf`, README | Un lector no técnico entiende hallazgos y límites |

## 6. Cronograma sugerido (4 semanas, ~24–30 h)
- **Semana 1:** descarga, diccionario, integración de módulos y target.
- **Semana 2:** EDA, features y baseline logística.
- **Semana 3:** modelos tree-based, validación temporal, calibración y SHAP.
- **Semana 4:** informe, presentación, limpieza de repo y publicación.

## 7. Entregables finales
- Repo reproducible con notebooks y scripts.
- Tabla comparativa de modelos (AUC, PR-AUC/F1, Brier/calibración).
- Figuras de importancia/SHAP y análisis de subgrupos.
- Informe ejecutivo y presentación breve.

## 8. Métricas de éxito
- AUC/PR-AUC y calibración reportadas en holdout temporal.
- Sin fuga de datos (features disponibles antes del periodo evaluado).
- Reproducibilidad con semilla y entorno fijo.
- Explicación clara de limitaciones (datos de encuesta, no causalidad).

## 9. Riesgos y mitigación
- **Tamaño y lentitud de ENAHO:** usar columnas necesarias y formatos parquet.
- **Definiciones de pobreza:** documentar target y fuentes; validar consistencia con sumaria.
- **Sobreajuste:** mantener modelos simples como baseline y reportar intervalos/variabilidad.

## 10. Cómo presentarlo en el CV
- "Desarrollé un modelo predictivo de pobreza con microdatos ENAHO, incorporando pesos muestrales, validación temporal e interpretabilidad con SHAP."
- "Comparé regresión logística, Random Forest y gradient boosting; documenté métricas, calibración y limitaciones en un informe reproducible."

## 11. Primeros pasos inmediatos
- [ ] Elegir años y módulos ENAHO.
- [ ] Descargar y documentar diccionario/target.
- [ ] Armar script de carga y unión de módulos.
- [ ] Definir métricas y esquema de validación.
