# Modelo predictivo de pobreza con microdatos ENAHO

<p class="sub">Grupo 2 — Ciencia de Datos / Estadística / IA · Julio Andre Carrillo Montero · Datos: INEI — ENAHO 2022–2025</p>

<p><a href="informe.pdf"><strong>📄 Descargar informe en PDF</strong></a> · <a href="https://github.com/Andre-Carrillo/enaho-pobreza-predictiva">Repositorio en GitHub</a></p>

## Resumen ejecutivo

Se construyó un modelo predictivo de pobreza monetaria de hogares peruanos con microdatos públicos de la ENAHO (2022–2025), integrando vivienda, demografía, educación, salud y empleo. El diseño respeta el diseño muestral (pesos de personas) y valida temporalmente: se entrena con 2022–2023, se calibra con 2024 y se evalúa en el holdout de 2025.

<div class="kpi">
<div><b>0.839</b><span>AUC-ROC ponderada en 2025 (LightGBM)</span></div>
<div><b>0.641</b><span>PR-AUC ponderada en 2025</span></div>
<div><b>0.136</b><span>Brier score (base)</span></div>
<div><b>35.5% vs 23.4%</b><span>Pobreza rural vs urbana, 2025</span></div>
</div>

- **Validación de datos:** al ponderar por `factor07 × mieperho`, la ENAHO reproduce la pobreza oficial del INEI con diferencias ≤ 0.05 pp en los cuatro años (27.52% vs 27.5% en 2022; 25.67% vs 25.7% en 2025).
- **Desempeño:** LightGBM alcanza **AUC 0.839** y **PR-AUC 0.641** en hogares no vistos de 2025. La regresión logística logra AUC 0.831 y Random Forest 0.821.
- **Calibración y umbral:** el LightGBM base ya está bien calibrado en media (probabilidad media 25.9% vs. 25.7% observado); la isotónica ajustada en 2024 deja el Brier prácticamente igual (0.136 → 0.136) y mejora el F1 al umbral 0.5 de 0.550 a 0.566 al elevar la tasa de positivos de 18.7% a 20.5%. Con el umbral que maximiza F1 en validación (0.32), el F1 en 2025 sube a 0.614 (tasa de positivos 35.3% vs. observado 25.7%).
- **Mayor riesgo:** hogares rurales (35.5%), Sierra norte, con jefe/a sin secundaria completa, viviendas con materiales precarios y mayor dependencia demográfica. El decil de mayor riesgo concentra **66.9%** de pobreza observada frente a **0.1%** en el decil de menor riesgo.
- **Interpretabilidad:** las variables más importantes según SHAP son mieperho, habitaciones_por_persona, educacion_promedio_adultos, tasa_empleo_adultos, dominio, tiene_cable.

> **Uso responsable:** el modelo estima riesgo de pobreza para priorización de programas o focalización analítica; no reemplaza la medición oficial del INEI ni establece relaciones causales.

## 1. Datos y target

Fuente: **INEI — ENAHO (Condiciones de Vida y Pobreza)**, portal de microdatos, periodo anual 2022–2025, módulos 01, 02, 03, 04, 05 y 34 (sumaria). Detalle en `docs/fuentes.md`.

- **Muestra integrada:** 135,492 hogares (34,213 en 2022; 33,886 en 2023; 33,691 en 2024; 33,702 en 2025).
- **Target:** `pobre = 1` si el hogar es pobre monetario (`pobreza` 1 o 2 en la sumaria). `pobre_extremo` y `vulnerable` se usan como descriptores.
- **Peso de personas:** `peso_persona = factor07 × mieperho`, necesario porque la pobreza es una tasa poblacional y no de hogares.
- **Exclusión anti-fuga:** no se usan ingreso (`inghog2d`), gasto (`gashog2d`), líneas de pobreza (`linea`, `lineav`), variables de ingreso del módulo 05 ni el estrato socioeconómico calculado (`estrsocial`).

### Validación de la ponderación contra cifras oficiales

| anio | n_hogares | pobreza_pct | pobreza_oficial_pct | pobreza_extrema_pct | vulnerable_pct |
|---|---|---|---|---|---|
| 2022.000 | 34,213 | 27.52 | 27.5 | 5.01 | 32.32 |
| 2023.000 | 33,886 | 29.05 | 29.0 | 5.75 | 31.43 |
| 2024.000 | 33,691 | 27.58 | 27.6 | 5.50 | 31.80 |
| 2025.000 | 33,702 | 25.67 | 25.7 | 4.65 | 32.75 |

![Evolución de la pobreza](figuras/01_pobreza_evolucion.png)

**Lectura:** la pobreza monetaria bajó de 29.05% (2023) a 27.58% (2024) y 25.67% (2025); la pobreza extrema se ubicó en 4.65% y los vulnerables no pobres representan 32.75% de las personas en 2025. La réplica exacta de las cifras oficiales valida el target y el sistema de pesos.

## 2. Análisis exploratorio

- **Brecha territorial (2025):** la pobreza rural (35.5%) casi duplica a la urbana (23.4%). Los dominios con mayor pobreza son Sierra norte, Sierra centro, Selva y Lima Metropolitana (por su peso poblacional) y los menores Costa centro, Costa sur y Costa norte.
- **Educación del jefe/a:** existe un gradiente marcado: hogares con jefe/a sin nivel o primaria incompleta concentran las tasas más altas, mientras que jefes con educación superior reducen sustancialmente la probabilidad.
- **Vivienda y servicios:** déficit de agua segura, desagüe, materiales adecuados y hacinamiento se asocian positivamente con pobreza.
- **Demografía:** hogares más grandes, con más menores de 14 años y mayor razón de dependencia tienen mayor riesgo; la tasa de empleo adulta por sí sola discrimina menos, lo que sugiere que importa la **calidad** del empleo (informalidad, sin contrato).

| dominio_nombre | pobreza_pct | n_hogares |
|---|---|---|
| Sierra norte | 40.2 | 1,993 |
| Sierra centro | 29.0 | 5,493 |
| Selva | 27.3 | 7,196 |
| Lima Metropolitana | 27.3 | 4,129 |
| Sierra sur | 23.5 | 4,489 |
| Costa norte | 21.6 | 4,896 |
| Costa sur | 13.8 | 2,254 |
| Costa centro | 13.6 | 3,252 |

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

| modelo | version | auc | pr_auc | brier | log_loss | f1 | tasa_predicha_pct | tasa_observada_pct | auc_sin_pesos |
|---|---|---|---|---|---|---|---|---|---|
| Logística | base | 0.831 | 0.619 | 0.139 | 0.424 | 0.528 | 18.0 | 25.7 | 0.850 |
| Random Forest | base | 0.821 | 0.602 | 0.144 | 0.439 | 0.441 | 12.8 | 25.7 | 0.841 |
| LightGBM | base | 0.839 | 0.641 | 0.136 | 0.416 | 0.550 | 18.7 | 25.7 | 0.856 |
| LightGBM | isotónica | 0.838 | 0.626 | 0.136 | 0.418 | 0.566 | 20.5 | 25.7 | 0.855 |
| LightGBM | isotónica + umbral F1 (0.32) | 0.838 | 0.626 | 0.136 | 0.418 | 0.614 | 35.3 | 25.7 | 0.855 |

![Curvas ROC y precisión-recall](figuras/03_curva_roc.png)

![Curva de calibración](figuras/04_calibracion.png)

- **Ganancia no lineal:** LightGBM supera a la logística en AUC (0.839 vs 0.831) y PR-AUC (0.641 vs 0.619), pero la logística sigue siendo un baseline competitivo y muy interpretable.
- **Random Forest** queda por debajo de ambos (0.821 de AUC), probablemente porque suaviza relaciones no lineales con `min_samples_leaf=25` y no aprovecha tan bien las interacciones.
- **Efecto de los pesos:** las métricas ponderadas difieren de las no ponderadas (AUC sin pesos: 0.856 vs ponderada: 0.839), lo que justifica reportar el diseño muestral.
- **Calibración:** la curva de confiabilidad muestra que el LightGBM base ya calibra bien en promedio (probabilidad media 25.9% vs. 25.7% observado). La isotónica ajustada en 2024 no reduce el Brier (0.136 → 0.136) pero mejora el F1 al umbral 0.5 (0.550 → 0.566); el umbral F1 de validación (0.32) eleva el F1 a 0.614 con una tasa de positivos del 35.3%. La elección del umbral es una decisión de política (costo de falsos positivos vs. falsos negativos).

## 5. Estabilidad temporal y subgrupos

**AUC ponderada por año y modelo:**

| anio | LightGBM | Logística | Random Forest |
|---|---|---|---|
| 2022.000 | 0.904 | 0.851 | 0.903 |
| 2023.000 | 0.892 | 0.838 | 0.896 |
| 2024.000 | 0.844 | 0.839 | 0.824 |
| 2025.000 | 0.838 | 0.831 | 0.821 |

![Pobreza observada vs predicha por dominio](figuras/07_subgrupos.png)

| subgrupo | n_hogares | pobreza_observada_pct | probabilidad_media_pct | auc | brier |
|---|---|---|---|---|---|
| Dominio: 1 | 4,896 | 21.6 | 24.3 | 0.821 | 0.132 |
| Dominio: 2 | 3,252 | 13.6 | 15.5 | 0.863 | 0.084 |
| Dominio: 3 | 2,254 | 13.8 | 17.3 | 0.820 | 0.100 |
| Dominio: 4 | 1,993 | 40.2 | 40.1 | 0.805 | 0.176 |
| Dominio: 5 | 5,493 | 29.0 | 30.8 | 0.830 | 0.147 |
| Dominio: 6 | 4,489 | 23.5 | 24.7 | 0.826 | 0.134 |
| Dominio: 7 | 7,196 | 27.3 | 29.1 | 0.831 | 0.142 |
| Dominio: 8 | 4,129 | 27.3 | 27.7 | 0.842 | 0.139 |

![Poder de discriminación por decil de riesgo](figuras/08_deciles_riesgo.png)

| decil | n_hogares | prob_media_pct | pobreza_observada_pct |
|---|---|---|---|
| 1.000 | 3,371 | 0.0 | 0.1 |
| 2.000 | 3,370 | 1.0 | 1.0 |
| 3.000 | 3,370 | 3.2 | 3.5 |
| 4.000 | 3,370 | 5.1 | 4.4 |
| 5.000 | 3,370 | 9.8 | 9.3 |
| 6.000 | 3,370 | 15.6 | 16.9 |
| 7.000 | 3,370 | 22.9 | 20.8 |
| 8.000 | 3,370 | 32.0 | 29.9 |
| 9.000 | 3,370 | 45.6 | 42.0 |
| 10.000 | 3,371 | 69.6 | 66.9 |

El modelo ordena adecuadamente el riesgo: la pobreza observada pasa de 0.1% en el decil 1 a 66.9% en el decil 10. En dominios con pocos hogares (Costa sur, Costa centro) el AUC tiene mayor variabilidad; en Lima Metropolitana y Selva el modelo mantiene buen desempeño. La brecha entre pobreza observada y predicha en algunos dominios sugiere revisar la calibración por subgrupo antes de un uso operativo.

## 6. Interpretabilidad (SHAP)

| variable | mean_abs_shap | direccion |
|---|---|---|
| mieperho | 0.3506 | mayor valor → mayor pobreza |
| habitaciones_por_persona | 0.3105 | mayor valor → menor pobreza |
| educacion_promedio_adultos | 0.2947 | mayor valor → menor pobreza |
| tasa_empleo_adultos | 0.2549 | mayor valor → menor pobreza |
| dominio | 0.1988 | variable categórica (ver figura SHAP) |
| tiene_cable | 0.1985 | mayor valor → menor pobreza |
| personas_por_dormitorio | 0.1793 | mayor valor → mayor pobreza |
| share_essalud | 0.1758 | mayor valor → menor pobreza |
| material_pisos | 0.1624 | variable categórica (ver figura SHAP) |
| promedio_horas_trabajadas | 0.1616 | mayor valor → menor pobreza |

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
- Duración aproximada del entrenamiento completo: 46 segundos en CPU.

## 9. Referencias

- INEI. *Microdatos — Encuesta Nacional de Hogares (ENAHO)*. https://proyectos.inei.gob.pe/microdatos/
- INEI (2025). *Perú: Evolución de la Pobreza Monetaria 2015–2024*.
- INEI (2026). *Perú: Evolución de la Pobreza Monetaria 2016–2025*.
- Lundberg, S. & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions*. NeurIPS.

<p class="footer">Informe generado automáticamente por <code>src/generar_informe.py</code> a partir de los resultados del pipeline. Proyecto de portafolio — Grupo 2 Ciencia de Datos / Estadística / IA.</p>
