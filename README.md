# Modelo predictivo de pobreza con microdatos ENAHO

**Grupo 2 — Ciencia de Datos / Estadística / IA**

Proyecto de ciencia de datos y estadística aplicada para predecir pobreza/vulnerabilidad con microdatos públicos de la ENAHO (INEI), incorporando pesos muestrales, validación rigurosa e interpretabilidad.

## Alcance

- Descarga y documentación de microdatos ENAHO.
- Limpieza, integración de módulos, EDA con pesos muestrales y feature engineering.
- Modelos comparables: regresión logística, Random Forest, XGBoost/LightGBM.
- Validación temporal/por año, calibración, SHAP y análisis de subgrupos.
- Informe reproducible + presentación breve.

## Stack

Python · pandas/polars · scikit-learn · XGBoost/LightGBM · SHAP · statsmodels · R/RStudio (opcional) · Quarto/LaTeX

## Estado

Fase 0 — planificación inicial. Ver [`PLAN.md`](./PLAN.md).

## Plan

El plan completo por fases, entregables y criterios de aceptación está en [`PLAN.md`](./PLAN.md).

## Estructura

```
enaho-pobreza-predictiva/
├── notebooks/
├── src/
├── reports/
├── docs/
├── data/raw/
├── data/processed/
├── data/interim/
├── models/
├── README.md
└── PLAN.md
```

## Autor

Julio Andre Carrillo Montero · [github.com/Andre-Carrillo](https://github.com/Andre-Carrillo)
