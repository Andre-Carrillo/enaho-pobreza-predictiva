# Metodología

## Unidad de análisis y target

- **Unidad:** hogar ENAHO (clave `conglome–vivienda–hogar`).
- **Target primario:** `pobre` = 1 si el hogar es pobre monetario (`pobreza` 1 o 2 en la sumaria).
- **Targets secundarios (descriptivos):** `pobre_extremo` y `vulnerable`.
- **Ponderadores:** `peso_hogar = factor07`; `peso_persona = factor07 × mieperho`. El entrenamiento y la evaluación usan `peso_persona` para alinear las métricas con la población de personas.

## Esquema de validación temporal

```
ENAHO 2022 ─┐
            ├─ Entrenamiento (68,099 hogares)
ENAHO 2023 ─┘
ENAHO 2024 ─── Validación / calibración (33,691 hogares)
ENAHO 2025 ─── Prueba holdout (33,702 hogares)
```

- No se mezclan años aleatoriamente: el test siempre es el año más reciente (2025).
- La selección de hiperparámetros y la calibración se hacen con 2024, nunca con 2025.
- Se reportan métricas **ponderadas** (poblacionales) y **sin pesos** para comparar el efecto de respetar el diseño muestral.

## Features (60)

- **Vivienda y servicios (módulo 01):** tipo de vivienda, materiales de paredes/pisos/techos, número de habitaciones y dormitorios, tenencia, fuente de agua, agua diaria, desagüe, electricidad, combustible de cocina, tenencia de fijo/celular/cable/internet y binarias de déficit (paredes/piso/techo adecuados, agua segura, desagüe seguro, cocina limpia).
- **Demografía (módulo 02):** tamaño del hogar, edad promedio, % menores de 14, % adultos mayores de 65, % mujeres, razón de dependencia, edad y sexo del jefe/a, jefe casado/conviviente, número de hijos.
- **Educación (módulo 03):** nivel educativo del jefe/a (1–12), educación promedio de adultos, % de adultos sin educación / con secundaria / con superior, analfabetismo adulto, matrícula de niños 6–17.
- **Salud (módulo 04):** % de miembros con cualquier seguro, % EsSalud, % SIS, % con enfermedad crónica.
- **Empleo (módulo 05):** tasa de empleo de adultos (14+), % independientes, % asalariados, % familiar no remunerado, % sin contrato, promedio de horas trabajadas, % que desea más horas; condición ocupacional, horas, asalariado y contrato del jefe/a.
- **Contexto geográfico:** dominio (8), estrato (1–8), área rural (estrato ≥ 6, definición INEI: localidades < 2,000 habitantes), número de miembros.

### Variables categóricas (one-hot)

`dominio`, `tipo_vivienda`, `material_paredes`, `material_pisos`, `material_techos`, `tenencia_vivienda`, `fuente_agua`, `desague_tipo`, `combustible_cocina`.

### Tratamiento de nulos

- Logistic Regression y Random Forest: imputación por mediana (numéricas) y moda (categóricas) dentro del pipeline, ajustado solo con el conjunto de entrenamiento.
- LightGBM: misma imputación para mantener un preprocesamiento común.
- Nulos relevantes documentados: `matricula_menores` (hogares sin niños 6–17), variables laborales del jefe/a (jefes no ocupados), `ratio_dependencia` (hogares sin adultos 15–64).

## Modelos

| Modelo | Configuración |
|---|---|
| **Regresión logística** | L2, solver `lbfgs`, `max_iter=3000`; C seleccionado en {0.1, 1, 10} por AUC ponderada en 2024. |
| **Random Forest** | 250 árboles, `min_samples_leaf=25`, `max_features='sqrt'`, semilla 42. |
| **LightGBM** | 3 configuraciones moderadas (450–700 árboles, `learning_rate` 0.02–0.04, 15–63 hojas); se elige la mejor AUC en 2024. |

### Calibración

El mejor modelo por AUC en 2024 se recalibra con **regresión isotónica** ajustada en 2024 usando `peso_persona`. Se reportan Brier, log-loss y curva de confiabilidad antes y después de calibrar.

### Umbral

Además del umbral 0.5, se evalúa el umbral que maximiza F1 ponderado en 2024 y se reporta su desempeño en 2025 (sin volver a ajustarlo).

## Métricas

- **AUC-ROC** y **PR-AUC (average precision)** ponderadas.
- **Brier score** y **log-loss** ponderados.
- Exactitud, precisión, recall y F1 al umbral elegido.
- **Calibración:** deciles de probabilidad predicha vs. frecuencia observada.
- **Subgrupos:** AUC y Brier por dominio y área; pobreza observada vs. predicha.
- **Deciles de riesgo:** capacidad de concentrar pobreza en el decil superior.
- **Interpretabilidad:** SHAP (TreeExplainer) sobre 2,500 hogares de prueba de 2025, agregando las contribuciones one-hot a su variable original.

## Limitaciones

- Es un modelo **predictivo**, no causal: las asociaciones no deben interpretarse como efectos de políticas.
- Los datos son una encuesta con error muestral y posible subreporte de ingresos; el target es el oficial del INEI.
- El desempeño puede degradarse con cambios estructurales (crisis, cambios metodológicos, inflación) y requiere monitoreo anual.
- Los modelos usan solo información de la ENAHO; no incorporan registros administrativos ni datos satelitales.
