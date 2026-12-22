"""Construye la base de hogares ENAHO (2022–2025) con variables explicativas.

Une los módulos 1 (vivienda y hogar), 2 (miembros), 3 (educación), 4 (salud)
y 5 (empleo e ingresos) con la sumaria (target de pobreza, pesos y gasto).
El archivo de salida es `data/processed/enaho_hogares.parquet`.

Uso:
    python -m src.preparar_datos --desde 2022 --hasta 2025
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "enaho"
OUT = ROOT / "data" / "processed"

KEYS = ["conglome", "vivienda", "hogar"]
DOMINIOS = {
    1: "Costa norte", 2: "Costa centro", 3: "Costa sur",
    4: "Sierra norte", 5: "Sierra centro", 6: "Sierra sur",
    7: "Selva", 8: "Lima Metropolitana",
}
DEPARTAMENTOS = {
    "01": "Amazonas", "02": "Áncash", "03": "Apurímac", "04": "Arequipa",
    "05": "Ayacucho", "06": "Cajamarca", "07": "Callao", "08": "Cusco",
    "09": "Huancavelica", "10": "Huánuco", "11": "Ica", "12": "Junín",
    "13": "La Libertad", "14": "Lambayeque", "15": "Lima", "16": "Loreto",
    "17": "Madre de Dios", "18": "Moquegua", "19": "Pasco", "20": "Piura",
    "21": "Puno", "22": "San Martín", "23": "Tacna", "24": "Tumbes",
    "25": "Ucayali",
}

# Tasas oficiales de pobreza monetaria (personas), INEI — usadas solo para validar
# que la ponderación reproduzca las cifras publicadas.
POBREZA_OFICIAL = {2022: 27.5, 2023: 29.0, 2024: 27.6, 2025: 25.7}

DICCIONARIO = {
    "pobre": "1 si el hogar es pobre monetario (pobreza 1 o 2 en la sumaria), 0 si no.",
    "pobre_extremo": "1 si el hogar es pobre extremo (pobreza = 1), 0 en otro caso.",
    "vulnerable": "1 si el hogar es no pobre pero vulnerable (pobrezav = 3), 0 en otro caso.",
    "peso_hogar": "factor07: factor de expansión anual del hogar.",
    "peso_persona": "factor07 * mieperho: ponderador de personas para tasas de pobreza.",
    "dominio": "Dominio geográfico ENAHO (1 costa norte … 8 Lima Metropolitana).",
    "estrato": "Estrato geográfico (1 ciudades grandes … 8 AER simple).",
    "mieperho": "Número de miembros del hogar (sumaria).",
    "edu_jefe": "Máximo nivel educativo alcanzado por el jefe/a (p301a, 1–12).",
    "jefe_condicion": "Condición ocupacional del jefe: 1 empleador, 2 independiente, 3/4 asalariado, 5 familiar no remunerado, 6 otro, 8 no ocupado.",
}

NUMERICAS = [
    "estrato", "mieperho", "area_rural",
    "habitaciones", "habitaciones_dormir", "personas_por_dormitorio",
    "habitaciones_por_persona", "paredes_adecuadas", "piso_adecuado",
    "techo_adecuado", "agua_segura", "agua_diaria", "desague_seguro",
    "electricidad", "cocina_limpia", "tiene_fijo", "tiene_celular",
    "tiene_cable", "tiene_internet",
    "edad_promedio", "share_menores_14", "share_adultos_65",
    "share_mujeres", "ratio_dependencia", "edad_jefe", "sexo_jefe",
    "jefe_casado", "n_hijos",
    "edu_jefe", "educacion_promedio_adultos", "share_adultos_sin_educacion",
    "share_adultos_secundaria", "share_adultos_superior", "analfabetismo_adultos",
    "matricula_menores",
    "share_seguro", "share_essalud", "share_sis", "share_enfermedad_cronica",
    "tasa_empleo_adultos", "share_independientes", "share_asalariados",
    "share_familiar_sin_pago", "share_sin_contrato", "promedio_horas_trabajadas",
    "share_desea_mas_horas", "jefe_ocupado", "jefe_condicion", "jefe_horas",
    "jefe_asalariado", "jefe_sin_contrato",
]
CATEGORICAS = [
    "dominio", "tipo_vivienda", "material_paredes", "material_pisos",
    "material_techos", "tenencia_vivienda", "fuente_agua", "desague_tipo",
    "combustible_cocina",
]
ID_COLS = [
    "anio", "conglome", "vivienda", "hogar", "ubigeo", "departamento",
    "peso_hogar", "peso_persona", "pobreza_codigo", "pobre", "pobre_extremo",
    "vulnerable", "ingreso_hogar", "gasto_hogar", "linea_pobreza",
    "linea_vulnerabilidad",
]


def _leer(anio: int, archivo: str, columnas: list[str]) -> pd.DataFrame:
    ruta = RAW / str(anio) / archivo
    if not ruta.exists():
        raise FileNotFoundError(f"Falta {ruta}. Ejecuta: python -m src.descargar_enaho")
    df = pd.read_stata(ruta, columns=columnas, convert_categoricals=False)
    if "codperso" in df.columns:
        df["codperso"] = df["codperso"].astype(str).str.strip()
    return df


def _bin(cond: pd.Series, fuente: pd.Series) -> pd.Series:
    """Convierte una condición booleana en 0/1 preservando NaN de la fuente."""
    return cond.astype(float).where(fuente.notna())


def construir_hogares(anio: int) -> pd.DataFrame:
    """Devuelve un registro por hogar con features, target y metadatos."""
    # ---------- Sumaria: target, pesos y metadatos ----------
    suma_cols = [
        "conglome", "vivienda", "hogar", "ubigeo", "dominio", "estrato",
        "mieperho", "pobreza", "pobrezav", "factor07", "inghog2d", "gashog2d",
        "linea", "lineav",
    ]
    base = _leer(anio, f"sumaria-{anio}.dta", suma_cols)
    base = base.rename(columns={
        "pobreza": "pobreza_codigo", "pobrezav": "pobrezav_codigo",
        "factor07": "peso_hogar", "inghog2d": "ingreso_hogar",
        "gashog2d": "gasto_hogar", "linea": "linea_pobreza",
        "lineav": "linea_vulnerabilidad",
    })
    base["anio"] = anio
    base["hh_id"] = base["conglome"] + "-" + base["vivienda"] + "-" + base["hogar"]
    base["pobre"] = base["pobreza_codigo"].isin([1, 2]).astype(int)
    base["pobre_extremo"] = base["pobreza_codigo"].eq(1).astype(int)
    base["vulnerable"] = base["pobrezav_codigo"].eq(3).astype(int)
    base["peso_persona"] = base["peso_hogar"] * base["mieperho"]
    base["ubigeo"] = base["ubigeo"].astype(str).str.zfill(6)
    base["departamento"] = base["ubigeo"].str[:2].map(DEPARTAMENTOS).fillna("Otro")
    # INEI: urbano = 2,000+ habitantes (estratos 1-5); rural = estratos 6-8
    base["area_rural"] = base["estrato"].ge(6).astype(float)

    # ---------- Módulo 1: vivienda y servicios ----------
    m1 = _leer(anio, f"enaho01-{anio}-100.dta", [
        "conglome", "vivienda", "hogar", "p101", "p102", "103_dummy" if False else "p103",
        "p103a", "p104", "p104a", "p105a", "p110", "p110c", "p111a",
        "p1121", "p113a", "p1141", "p1142", "p1143", "p1144",
    ])
    m1["hh_id"] = m1["conglome"] + "-" + m1["vivienda"] + "-" + m1["hogar"]
    feats_m1 = pd.DataFrame({"hh_id": m1["hh_id"]})
    feats_m1["tipo_vivienda"] = m1["p101"]
    feats_m1["material_paredes"] = m1["p102"]
    feats_m1["material_pisos"] = m1["p103"]
    feats_m1["material_techos"] = m1["p103a"]
    feats_m1["habitaciones"] = m1["p104"]
    feats_m1["habitaciones_dormir"] = m1["p104a"]
    feats_m1["tenencia_vivienda"] = m1["p105a"]
    feats_m1["fuente_agua"] = m1["p110"]
    feats_m1["agua_diaria"] = _bin(m1["p110c"].eq(1), m1["p110c"])
    feats_m1["desague_tipo"] = m1["p111a"]
    feats_m1["combustible_cocina"] = m1["p113a"]
    feats_m1["paredes_adecuadas"] = _bin(m1["p102"].isin([1, 2]), m1["p102"])
    feats_m1["piso_adecuado"] = _bin(m1["p103"].isin([1, 2, 3, 4, 5]), m1["p103"])
    feats_m1["techo_adecuado"] = _bin(m1["p103a"].isin([1, 2, 3, 4]), m1["p103a"])
    feats_m1["agua_segura"] = _bin(m1["p110"].isin([1, 2]), m1["p110"])
    feats_m1["desague_seguro"] = _bin(m1["p111a"].isin([1, 2, 3, 4]), m1["p111a"])
    feats_m1["electricidad"] = _bin(m1["p1121"].eq(1), m1["p1121"])
    feats_m1["cocina_limpia"] = _bin(m1["p113a"].isin([1, 2, 3]), m1["p113a"])
    feats_m1["tiene_fijo"] = _bin(m1["p1141"].eq(1), m1["p1141"])
    feats_m1["tiene_celular"] = _bin(m1["p1142"].eq(1), m1["p1142"])
    feats_m1["tiene_cable"] = _bin(m1["p1143"].eq(1), m1["p1143"])
    feats_m1["tiene_internet"] = _bin(m1["p1144"].eq(1), m1["p1144"])
    feats_m1 = feats_m1.drop_duplicates("hh_id")

    # ---------- Módulo 2: miembros del hogar ----------
    m2 = _leer(anio, f"enaho01-{anio}-200.dta", [
        "conglome", "vivienda", "hogar", "codperso", "p203", "p204", "p207",
        "p208a", "p209",
    ])
    m2["hh_id"] = m2["conglome"] + "-" + m2["vivienda"] + "-" + m2["hogar"]
    m2["pid"] = m2["hh_id"] + "-" + m2["codperso"]
    m2 = m2[m2["p204"].fillna(1).ne(2) & m2["p208a"].notna()].copy()
    m2["menor14"] = m2["p208a"].lt(14).astype(float)
    m2["adulto65"] = m2["p208a"].ge(65).astype(float)
    m2["mujer"] = m2["p207"].eq(2).astype(float)
    m2["edad_laboral"] = m2["p208a"].between(15, 64).astype(float)
    m2["hijo"] = m2["p203"].eq(3).astype(float)
    m2["_es_jefe"] = m2["p203"].eq(1).astype(int)

    agg2 = m2.groupby("hh_id").agg(
        n_miembros_mod2=("pid", "size"),
        edad_promedio=("p208a", "mean"),
        share_menores_14=("menor14", "mean"),
        share_adultos_65=("adulto65", "mean"),
        share_mujeres=("mujer", "mean"),
        n_hijos=("hijo", "sum"),
        n_adultos_laborales=("edad_laboral", "sum"),
    )
    agg2["ratio_dependencia"] = (
        (agg2["share_menores_14"] + agg2["share_adultos_65"]) * agg2["n_miembros_mod2"]
    ) / agg2["n_adultos_laborales"].replace(0, np.nan)

    jefe = (
        m2.sort_values(["hh_id", "_es_jefe", "codperso"], ascending=[True, False, True])
        .drop_duplicates("hh_id", keep="first")
        .set_index("hh_id")
    )
    jefe_feats = pd.DataFrame(index=jefe.index)
    jefe_feats["edad_jefe"] = jefe["p208a"]
    jefe_feats["sexo_jefe"] = jefe["p207"].eq(2).astype(float)
    jefe_feats["jefe_casado"] = jefe["p209"].isin([1, 2]).astype(float)
    jefe_pid = jefe["pid"].rename("jefe_pid")

    # ---------- Módulo 3: educación ----------
    m3 = _leer(anio, f"enaho01a-{anio}-300.dta", [
        "conglome", "vivienda", "hogar", "codperso", "p301a", "p302", "p307",
    ])
    m3["hh_id"] = m3["conglome"] + "-" + m3["vivienda"] + "-" + m3["hogar"]
    m3["pid"] = m3["hh_id"] + "-" + m3["codperso"]
    m3 = m3.drop_duplicates("pid")
    m3 = m3.merge(m2[["pid", "hh_id", "p208a"]], on="pid", how="inner", suffixes=("", "_m2"))
    m3["adulto"] = m3["p208a"].ge(18)
    m3["nino_esc"] = m3["p208a"].between(6, 17)
    edu = m3.groupby("hh_id").agg(
        educacion_promedio_adultos=("p301a", lambda s: s[m3.loc[s.index, "adulto"]].mean()),
        share_adultos_sin_educacion=("p301a", lambda s: (s[m3.loc[s.index, "adulto"]] <= 1).mean()),
        share_adultos_secundaria=("p301a", lambda s: (s[m3.loc[s.index, "adulto"]] >= 6).mean()),
        share_adultos_superior=("p301a", lambda s: (s[m3.loc[s.index, "adulto"]] >= 8).mean()),
        analfabetismo_adultos=("p302", lambda s: (s[m3.loc[s.index, "p208a"].ge(15)] == 2).mean()),
        matricula_menores=("p307", lambda s: (s[m3.loc[s.index, "nino_esc"]] == 1).mean()),
    )
    edu_jefe = m3.set_index("pid")["p301a"].reindex(jefe_pid.values).set_axis(jefe_pid.index)

    # ---------- Módulo 4: salud y seguro ----------
    m4_cols = ["conglome", "vivienda", "hogar", "codperso", "p401"] + [f"p419{i}" for i in range(1, 9)]
    m4 = _leer(anio, f"enaho01a-{anio}-400.dta", m4_cols)
    m4["hh_id"] = m4["conglome"] + "-" + m4["vivienda"] + "-" + m4["hogar"]
    m4["pid"] = m4["hh_id"] + "-" + m4["codperso"]
    m4 = m4.drop_duplicates("pid").merge(m2[["pid"]], on="pid", how="inner")
    seguros = m4[[f"p419{i}" for i in range(1, 9)]].eq(1)
    m4["seguro"] = seguros.any(axis=1)
    m4["essalud"] = m4["p4191"].eq(1)
    m4["sis"] = m4["p4195"].eq(1)
    m4["cronica"] = m4["p401"].eq(1)
    salud = m4.groupby("hh_id").agg(
        share_seguro=("seguro", "mean"),
        share_essalud=("essalud", "mean"),
        share_sis=("sis", "mean"),
        share_enfermedad_cronica=("cronica", "mean"),
    )

    # ---------- Módulo 5: empleo ----------
    m5_cols = [
        "conglome", "vivienda", "hogar", "codperso", "p501", "p502", "p503",
        "p507", "p511a", "p513t", "p521",
    ]
    m5 = _leer(anio, f"enaho01a-{anio}-500.dta", m5_cols)
    m5["hh_id"] = m5["conglome"] + "-" + m5["vivienda"] + "-" + m5["hogar"]
    m5["pid"] = m5["hh_id"] + "-" + m5["codperso"]
    m5 = m5.drop_duplicates("pid").merge(
        m2[["pid", "hh_id", "p208a"]], on="pid", how="inner", suffixes=("", "_m2")
    )
    m5 = m5[m5["p208a"].ge(14)].copy()
    m5["ocupado"] = (m5["p501"].eq(1) | m5["p502"].eq(1) | m5["p503"].eq(1))
    m5["independiente"] = m5["p507"].isin([1, 2]).astype(float).where(m5["ocupado"])
    m5["asalariado"] = m5["p507"].isin([3, 4]).astype(float).where(m5["ocupado"])
    m5["familiar_sin_pago"] = m5["p507"].eq(5).astype(float).where(m5["ocupado"])
    m5["sin_contrato"] = m5["p511a"].eq(7).astype(float).where(m5["ocupado"])
    m5["horas"] = m5["p513t"].where(m5["ocupado"])
    m5["desea_mas_horas"] = m5["p521"].eq(1).astype(float).where(m5["ocupado"])

    empleo = m5.groupby("hh_id").agg(
        tasa_empleo_adultos=("ocupado", "mean"),
        share_independientes=("independiente", "mean"),
        share_asalariados=("asalariado", "mean"),
        share_familiar_sin_pago=("familiar_sin_pago", "mean"),
        share_sin_contrato=("sin_contrato", "mean"),
        promedio_horas_trabajadas=("horas", "mean"),
        share_desea_mas_horas=("desea_mas_horas", "mean"),
    )
    head = m5.set_index("pid").reindex(jefe_pid.values)
    head.index = jefe_pid.index
    jefe_laboral = pd.DataFrame(index=head.index)
    jefe_laboral["jefe_ocupado"] = head["ocupado"].astype(float)
    cond = head["p507"].where(head["ocupado"])
    cond = cond.where(cond.isin([1, 2, 3, 4, 5]), 6)
    jefe_laboral["jefe_condicion"] = cond.fillna(8)
    jefe_laboral["jefe_horas"] = head["p513t"].where(head["ocupado"])
    asal = head["p507"].isin([3, 4]).astype(float).where(head["ocupado"])
    jefe_laboral["jefe_asalariado"] = asal
    jefe_laboral["jefe_sin_contrato"] = head["p511a"].eq(7).astype(float).where(head["ocupado"])

    # ---------- Ensamble a nivel de hogar ----------
    hh = base.merge(feats_m1, on="hh_id", how="left")
    hh = hh.merge(agg2, on="hh_id", how="left")
    hh = hh.merge(jefe_feats, on="hh_id", how="left")
    hh["edu_jefe"] = hh["hh_id"].map(edu_jefe)
    hh = hh.merge(edu, on="hh_id", how="left")
    hh = hh.merge(salud, on="hh_id", how="left")
    hh = hh.merge(empleo, on="hh_id", how="left")
    hh = hh.merge(jefe_laboral, on="hh_id", how="left")

    hh["personas_por_dormitorio"] = hh["mieperho"] / hh["habitaciones_dormir"].replace(0, np.nan)
    hh["habitaciones_por_persona"] = hh["habitaciones"] / hh["mieperho"].replace(0, np.nan)

    # Validación de cobertura del roster de miembros
    if "n_miembros_mod2" in hh:
        hh["n_miembros_mod2"] = hh["n_miembros_mod2"].fillna(hh["mieperho"])
    return hh


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--desde", type=int, default=2022)
    ap.add_argument("--hasta", type=int, default=2025)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    partes = []
    for anio in range(args.desde, args.hasta + 1):
        print(f"Preparando ENAHO {anio}...", flush=True)
        partes.append(construir_hogares(anio))
    df = pd.concat(partes, ignore_index=True)

    faltantes = [c for c in NUMERICAS + CATEGORICAS if c not in df.columns]
    if faltantes:
        raise RuntimeError(f"Faltan features: {faltantes}")
    assert not set(NUMERICAS + CATEGORICAS) & {
        "ingreso_hogar", "gasto_hogar", "linea_pobreza", "linea_vulnerabilidad",
        "pobreza_codigo", "pobrezav_codigo", "peso_hogar", "peso_persona",
    }, "Fuga de información: variable de target/peso en features"

    df.to_parquet(OUT / "enaho_hogares.parquet", index=False)

    # Validación de ponderación contra tasas oficiales INEI
    val = (
        df.groupby("anio")
        .apply(
            lambda g: pd.Series({
                "n_hogares": len(g),
                "pobreza_estimada_pct": 100 * np.average(g["pobre"], weights=g["peso_persona"]),
                "pobreza_extrema_pct": 100 * np.average(g["pobre_extremo"], weights=g["peso_persona"]),
                "vulnerable_pct": 100 * np.average(g["vulnerable"], weights=g["peso_persona"]),
            }),
            include_groups=False,
        )
        .reset_index()
    )
    val["pobreza_oficial_pct"] = val["anio"].map(POBREZA_OFICIAL)
    val["diferencia_pp"] = val["pobreza_estimada_pct"] - val["pobreza_oficial_pct"]
    val.to_csv(OUT / "validacion_ponderacion.csv", index=False)

    meta = {
        "fuente": "INEI — ENAHO (Condiciones de Vida y Pobreza), módulos 1, 2, 3, 4, 5 y 34",
        "anios": [int(x) for x in sorted(df["anio"].unique())],
        "n_hogares": int(len(df)),
        "columnas_id": ID_COLS,
        "features_numericas": NUMERICAS,
        "features_categoricas": CATEGORICAS,
        "diccionario": DICCIONARIO,
        "exclusiones_anti_fuga": [
            "ingreso_hogar (inghog2d)", "gasto_hogar (gashog2d)", "linea_pobreza (linea)",
            "linea_vulnerabilidad (lineav)", "estrato socioeconómico (estrsocial)",
        ],
    }
    (OUT / "features.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    print(val.to_string(index=False))
    print(f"Guardado: {OUT / 'enaho_hogares.parquet'} ({len(df):,} hogares, {len(NUMERICAS) + len(CATEGORICAS)} features)")


if __name__ == "__main__":
    main()
