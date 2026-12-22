# Diccionario de datos — `data/processed/enaho_hogares.parquet`

Un registro por hogar (`anio`, `conglome`, `vivienda`, `hogar`). 135,492 hogares de 2022–2025.

## Metadatos y target

| Columna | Descripción |
|---|---|
| `anio` | Año de la ENAHO (2022–2025) |
| `conglome`, `vivienda`, `hogar` | Claves del hogar (texto) |
| `ubigeo`, `departamento` | Ubicación geográfica (departamento derivado del ubigeo) |
| `dominio`, `estrato` | Dominio geográfico (1–8) y estrato geográfico (1–8) |
| `mieperho` | Número de miembros del hogar |
| `peso_hogar` | `factor07`: factor de expansión anual del hogar |
| `peso_persona` | `factor07 × mieperho`: ponderador de personas |
| `pobreza_codigo` | Código original: 1 pobre extremo, 2 pobre no extremo, 3 no pobre |
| `pobre` | **Target binario:** 1 si pobre monetario (código 1 o 2), 0 si no |
| `pobre_extremo` | 1 si pobre extremo (código 1), 0 si no |
| `vulnerable` | 1 si no pobre pero vulnerable (`pobrezav` = 3), 0 si no |
| `ingreso_hogar` | `inghog2d` — ingreso neto total del hogar (S/) — **solo descriptivo** |
| `gasto_hogar` | `gashog2d` — gasto total del hogar (S/) — **solo descriptivo** |
| `linea_pobreza`, `linea_vulnerabilidad` | Línea de pobreza total y línea de vulnerabilidad — **solo descriptivo** |

## Features de vivienda y servicios (módulo 01)

| Variable | Descripción |
|---|---|
| `tipo_vivienda` | `p101` (1 casa independiente … 8 otro) |
| `material_paredes` | `p102` (1 ladrillo/cemento … 9 otro) |
| `material_pisos` | `p103` (1 parquet … 7 otro) |
| `material_techos` | `p103a` (1 concreto armado … 8 otro) |
| `habitaciones`, `habitaciones_dormir` | `p104`, `p104a` |
| `tenencia_vivienda` | `p105a` (1 alquilada, 2 propia pagada, … 7 otra) |
| `fuente_agua` | `p110` (1 red pública dentro, … 8 río/acequia/lago) |
| `agua_diaria` | 1 si `p110c` = 1 (agua todos los días) |
| `desague_tipo` | `p111a` (1 red pública dentro … 9 campo abierto) |
| `combustible_cocina` | `p113a` (1 electricidad, 2 GLP, 3 gas natural, 5 carbón, 6 leña, 7 otro, 8 no cocinan) |
| `paredes_adecuadas`, `piso_adecuado`, `techo_adecuado` | 1 si material predominante adecuado (ladrillo/piedra; parquet/laminado/loseta/madera/cemento; concreto/madera/tejas/calamina) |
| `agua_segura`, `desague_seguro`, `electricidad`, `cocina_limpia` | Indicadores binarios de servicios básicos (NaN si falta la fuente) |
| `tiene_fijo`, `tiene_celular`, `tiene_cable`, `tiene_internet` | Tenencia de servicios del hogar (`p1141`–`p1144`) |

## Demografía (módulo 02)

| Variable | Descripción |
|---|---|
| `edad_promedio` | Promedio de edad de los miembros |
| `share_menores_14` | Proporción de miembros < 14 años |
| `share_adultos_65` | Proporción de miembros ≥ 65 años |
| `share_mujeres` | Proporción de mujeres |
| `ratio_dependencia` | (menores de 14 + adultos ≥ 65) / adultos 15–64 |
| `edad_jefe`, `sexo_jefe` | Edad del jefe/a; 1 si es mujer |
| `jefe_casado` | 1 si el jefe/a es casado(a) o conviviente |
| `n_hijos` | Número de hijos/as en el hogar (`p203` = 3) |

## Educación (módulo 03)

| Variable | Descripción |
|---|---|
| `edu_jefe` | Máximo nivel educativo del jefe/a (`p301a`, 1–12) |
| `educacion_promedio_adultos` | Promedio de `p301a` en adultos ≥ 18 años |
| `share_adultos_sin_educacion` | Proporción de adultos con `p301a` ≤ 1 |
| `share_adultos_secundaria` | Proporción de adultos con secundaria completa o más (`p301a` ≥ 6) |
| `share_adultos_superior` | Proporción de adultos con educación superior (`p301a` ≥ 8) |
| `analfabetismo_adultos` | Proporción de adultos ≥ 15 que no saben leer/escribir (`p302` = 2) |
| `matricula_menores` | Proporción de niños 6–17 matriculados (`p307` = 1) |

## Salud (módulo 04)

| Variable | Descripción |
|---|---|
| `share_seguro` | Proporción de miembros afiliados a cualquier seguro (`p4191`–`p4198` = 1) |
| `share_essalud` | Proporción afiliada a EsSalud |
| `share_sis` | Proporción afiliada al SIS |
| `share_enfermedad_cronica` | Proporción con enfermedad/malestar crónico (`p401` = 1) |

## Empleo (módulo 05, personas de 14+)

| Variable | Descripción |
|---|---|
| `tasa_empleo_adultos` | Proporción de adultos 14+ ocupados (`p501`/`p502`/`p503` = 1) |
| `share_independientes` | Proporción de ocupados independientes/empleadores (`p507` ∈ {1,2}) |
| `share_asalariados` | Proporción de ocupados asalariados (`p507` ∈ {3,4}) |
| `share_familiar_sin_pago` | Proporción de ocupados familiares no remunerados (`p507` = 5) |
| `share_sin_contrato` | Proporción de ocupados sin contrato (`p511a` = 7) |
| `promedio_horas_trabajadas` | Promedio de horas trabajadas la semana pasada (`p513t`) |
| `share_desea_mas_horas` | Proporción de ocupados que desean trabajar más horas (`p521` = 1) |
| `jefe_ocupado`, `jefe_condicion`, `jefe_horas` | Condición del jefe/a: ocupado; 1 empleador, 2 independiente, 3/4 asalariado, 5 familiar no remunerado, 6 otro, 8 no ocupado; horas trabajadas |
| `jefe_asalariado`, `jefe_sin_contrato` | Indicadores del jefe/a asalariado y sin contrato |

## Derivadas

| Variable | Descripción |
|---|---|
| `area_rural` | `estrato` ≥ 6 (localidades < 2,000 habitantes, definición INEI) |
| `personas_por_dormitorio` | `mieperho` / `habitaciones_dormir` (hacinamiento) |
| `habitaciones_por_persona` | `habitaciones` / `mieperho` |
| `n_miembros_mod2` | Conteo de miembros del roster (control; coincide con `mieperho`) |

## Exclusiones anti-fuga

No se usan como features: `ingreso_hogar`, `gasto_hogar`, `linea_pobreza`, `linea_vulnerabilidad`, variables de ingreso del módulo 05, `estrsocial` ni componentes de ingreso/gasto.
