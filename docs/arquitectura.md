# Arquitectura del proyecto

```
INEI — Microdatos ENAHO (portal web)
        │  src/descargar_enaho.py  (descubre código anual + descarga STATA + SHA-256)
        ▼
data/raw/enaho/{anio}/
  enaho01-YYYY-100.dta   (vivienda y hogar)
  enaho01-YYYY-200.dta   (miembros)
  enaho01a-YYYY-300.dta  (educación)
  enaho01a-YYYY-400.dta  (salud)
  enaho01a-YYYY-500.dta  (empleo)
  sumaria-YYYY.dta       (target, pesos, ingreso/gasto)
        │  src/preparar_datos.py  (merge por hogar y persona, features, anti-fuga)
        ▼
data/processed/
  enaho_hogares.parquet      (135,492 hogares × 60 features + target + metadatos)
  features.json              (listas de features, diccionario, exclusiones)
  validacion_ponderacion.csv (control contra cifras oficiales INEI)
        │
        ├── src/eda.py               → reports/eda_*.csv + reports/figuras/01,02,09
        │
        ├── src/entrenar_modelos.py
        │      ├── split temporal: 2022–2023 train | 2024 validación/calibración | 2025 test
        │      ├── pipeline sklearn: imputación + escalado + one-hot
        │      ├── Logística (C tuning) · Random Forest · LightGBM (3 configs)
        │      ├── calibración isotónica (2024) y umbral F1
        │      ├── métricas ponderadas y sin pesos, subgrupos, deciles
        │      └── SHAP (TreeExplainer) sobre 2,500 hogares de prueba
        │      → models/*.joblib, reports/metricas*.csv, reports/figuras/03,04,05,06,07,08
        │
        └── src/generar_informe.py   → reports/informe.md / .html / .pdf
```

## Componentes

| Componente | Archivo | Rol |
|---|---|---|
| Descarga | `src/descargar_enaho.py` | Descubre código ENAHO anual, descarga módulos STATA, extrae `.dta` y registra manifiesto con SHA-256 |
| Preparación | `src/preparar_datos.py` | Integra módulos 01–05 con sumaria, construye features de hogar, target y pesos; valida contra cifras oficiales |
| EDA | `src/eda.py` | Tablas y figuras ponderadas: evolución, dominio, área, educación, correlaciones |
| Modelado | `src/entrenar_modelos.py` | Entrena, calibra, evalúa, explica con SHAP y guarda modelos/métricas/figuras |
| Informe | `src/generar_informe.py` | Genera memo ejecutivo en Markdown, HTML y PDF |
| Orquestación | `src/run_pipeline.py` | Corre las cinco etapas con opciones `--skip-*` |
| Notebooks | `src/generar_notebooks.py`, `notebooks/` | Ejecuta y guarda los tres notebooks narrativos con outputs |
| Pruebas | `tests/test_datos.py` | Anti-fuga, unicidad de llaves, ponderación vs. INEI, rangos de features |

## Decisiones de diseño

- **Integración por llave compuesta:** `conglome-vivienda-hogar` para hogar y `...+codperso` para personas. Los códigos vienen como texto con ceros a la izquierda en los `.dta`, por lo que no se convierten a numérico.
- **Un registro por hogar:** las variables de módulos de personas se agregan a nivel de hogar (medias, shares, indicadores del jefe/a) para evitar duplicar hogares.
- **Sin fuga:** no se usan ingresos, gastos, líneas de pobreza ni el estrato socioeconómico como features; solo determinantes observables.
- **Replica de cifras oficiales:** la validación con `factor07 × mieperho` reproduce las tasas del INEI; esto se usa como test automático.
- **Reproducibilidad:** semilla fija, versiones en `requirements.txt`, manifiesto de datos con hash, datos crudos/procesados ignorados por Git y pipeline de un comando.
