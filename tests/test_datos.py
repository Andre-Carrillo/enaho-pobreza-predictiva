from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.preparar_datos import CATEGORICAS, NUMERICAS, POBREZA_OFICIAL

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed" / "enaho_hogares.parquet"

pytestmark = pytest.mark.skipif(
    not PROCESSED.exists(),
    reason="Datos procesados no disponibles; ejecuta: python -m src.preparar_datos",
)


@pytest.fixture(scope="module")
def df():
    return pd.read_parquet(PROCESSED)


def test_sin_fuga_de_informacion():
    prohibidas = {
        "ingreso_hogar", "gasto_hogar", "linea_pobreza", "linea_vulnerabilidad",
        "pobreza_codigo", "pobrezav_codigo", "peso_hogar", "peso_persona",
        "pobre", "pobre_extremo", "vulnerable",
    }
    assert not prohibidas & set(NUMERICAS + CATEGORICAS)


def test_llaves_unicas_y_target_valido(df):
    assert not df.duplicated(["anio", "conglome", "vivienda", "hogar"]).any()
    assert set(df["pobre"].unique()) <= {0, 1}
    assert (df["peso_persona"] > 0).all()
    assert (df["mieperho"] >= 1).all()


def test_ponderacion_reproduce_pobreza_oficial(df):
    for anio, oficial in POBREZA_OFICIAL.items():
        g = df[df["anio"].eq(anio)]
        estimada = 100 * np.average(g["pobre"], weights=g["peso_persona"])
        assert abs(estimada - oficial) < 0.3, f"{anio}: {estimada:.2f} vs {oficial}"


def test_features_presentes_y_rango(df):
    assert len(df) > 130_000
    for c in NUMERICAS + CATEGORICAS:
        assert c in df.columns
    assert df["edu_jefe"].dropna().between(1, 12).all()
    assert df["ratio_dependencia"].dropna().ge(0).all()
