# Fuentes de datos — ENAHO (INEI)

## Origen

Los microdatos se descargan del portal de **Microdatos del INEI** (`https://proyectos.inei.gob.pe/microdatos/`), encuesta **Condiciones de Vida y Pobreza — ENAHO**, periodo **Anual (Ene–Dic)**, en formato **STATA (.dta)**.

El script `src/descargar_enaho.py` descubre el código de encuesta de cada año y descarga los módulos usados:

| Módulo | Contenido | Uso en el proyecto |
|---|---|---|
| **01** | Características de la Vivienda y del Hogar | Materiales, servicios, tenencia, conectividad |
| **02** | Características de los Miembros del Hogar | Demografía, jefe/a de hogar, parentesco |
| **03** | Educación | Nivel educativo, alfabetismo, matrícula |
| **04** | Salud | Seguro de salud, enfermedad crónica |
| **05** | Empleo e Ingresos | Condición ocupacional, horas, contrato |
| **34** | Sumarias (variables calculadas) | Target de pobreza, ponderadores, ingreso y gasto |

| Año | Código de encuesta | Hogares en sumaria |
|---|---|---|
| 2022 | 784 | 34,213 |
| 2023 | 906 | 33,886 |
| 2024 | 966 | 33,691 |
| 2025 | 1031 | 33,702 |

- **Manifiesto:** `data/raw/enaho/manifest_enaho.csv` registra año, código, módulo, URL, archivo `.zip`/`.dta`, tamaño y SHA-256.
- **Cobertura:** 24 módulos descargados (4 años × 6 módulos), 135,492 hogares en la base integrada.

## Variables clave

### Target de pobreza (sumaria, módulo 34)

| Variable | Descripción | Codificación |
|---|---|---|
| `pobreza` | Pobreza monetaria del hogar | 1 = pobre extremo, 2 = pobre no extremo, 3 = no pobre |
| `pobrezav` | Pobreza y vulnerabilidad | 1 = pobre extremo, 2 = pobre no extremo, 3 = vulnerable no pobre, 4 = no vulnerable |
| `linea` / `lineav` | Línea de pobreza total y de vulnerabilidad | S/ per cápita mensual |
| `inghog2d`, `gashog2d` | Ingreso neto y gasto total del hogar | S/ anuales (solo descriptivo) |
| `factor07` | Factor de expansión anual del hogar | Ponderador |
| `mieperho` | Número de miembros del hogar | Personas |

**Definición operativa del target binario:** `pobre = 1` si `pobreza ∈ {1, 2}` (pobre extremo o no extremo); `pobre_extremo = 1` si `pobreza = 1`; `vulnerable = 1` si `pobrezav = 3`.

### Ponderación y validación

La pobreza monetaria es una tasa de **personas**, no de hogares. Por eso el ponderador de evaluación es:

```
peso_persona = factor07 × mieperho
```

Al aplicar `peso_persona` a `pobre`, la ENAHO reproduce las cifras oficiales del INEI con diferencias menores a 0.05 pp:

| Año | Pobreza estimada (%) | Pobreza oficial INEI (%) | Diferencia (pp) |
|---|---|---|---|
| 2022 | 27.52 | 27.5 | +0.02 |
| 2023 | 29.05 | 29.0 | +0.05 |
| 2024 | 27.58 | 27.6 | −0.02 |
| 2025 | 25.67 | 25.7 | −0.03 |

Referencias oficiales: INEI, *Perú: Evolución de la Pobreza Monetaria* (cifras 2024 y 2025 publicadas en mayo de 2025 y mayo de 2026).

## Decisiones anti-fuga de información

El target se define a partir del gasto/ingreso (vía línea de pobreza). Para predecir sin fuga **no se usan como features**:

- `inghog2d`, `gashog2d`, `linea`, `lineav`.
- Componentes de ingreso/gasto de la sumaria.
- `estrsocial` (estrato socioeconómico calculado por el INEI, potencialmente derivado de variables de bienestar).
- Variables de ingresos del módulo 05 (p524 y siguientes).

Las features se restringen a características observables de vivienda, demografía, educación, salud y empleo.

## Notas

- Los archivos crudos y procesados **no se versionan** (se regeneran con el pipeline).
- La encuesta es representativa a nivel nacional, urbano/rural y por dominios; las estimaciones por departamento/subgrupos pequeños tienen mayor error muestral.
