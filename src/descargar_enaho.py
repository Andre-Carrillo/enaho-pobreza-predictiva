"""Descarga los módulos de la ENAHO (INEI) usados en el proyecto.

Descubre los códigos de encuesta de cada año en el portal de microdatos del INEI,
descarga los módulos en formato STATA, los extrae y registra un manifiesto con
URL, tamaño y SHA-256. Uso:

    python -m src.descargar_enaho --desde 2022 --hasta 2025
"""
from __future__ import annotations

import argparse
import hashlib
import html
import io
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

BASE = "https://proyectos.inei.gob.pe/microdatos/"
ENCUESTA = "Condiciones de Vida y Pobreza - ENAHO"
PERIODO_ANUAL = "55"
MODULOS = {
    1: "Características de la Vivienda y del Hogar",
    2: "Características de los Miembros del Hogar",
    3: "Educación",
    4: "Salud",
    5: "Empleo e Ingresos",
    34: "Sumarias (Variables Calculadas)",
}
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "enaho"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def descubrir_codigo(session: requests.Session, anio: int) -> str:
    """Obtiene el código de encuesta ENAHO anual para un año."""
    r = session.post(
        BASE + "cambiaPeriodo.asp",
        data={
            "bandera": "1",
            "_cmbEncuesta": ENCUESTA,
            "_cmbAnno": str(anio),
            "_cmbTrimestre": PERIODO_ANUAL,
        },
        timeout=90,
    )
    r.raise_for_status()
    texto = r.content.decode("latin-1", errors="replace")
    m = re.search(r"/iinei/srienaho/descarga/STATA/(\d+)-Modulo34\.zip", texto)
    if not m:
        raise RuntimeError(f"No se encontró código ENAHO para {anio}")
    return m.group(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--desde", type=int, default=2022)
    ap.add_argument("--hasta", type=int, default=2025)
    ap.add_argument("--modulos", default="1,2,3,4,5,34")
    args = ap.parse_args()
    modulos = [int(x) for x in args.modulos.split(",")]

    RAW.mkdir(parents=True, exist_ok=True)
    manifest_path = RAW / "manifest_enaho.csv"
    filas = []
    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0 (proyecto academico ENAHO)"})

    for anio in range(args.desde, args.hasta + 1):
        codigo = descubrir_codigo(session, anio)
        carpeta = RAW / str(anio)
        carpeta.mkdir(parents=True, exist_ok=True)
        for mod in modulos:
            etiqueta = f"{mod:02d}"
            url = f"https://proyectos.inei.gob.pe/iinei/srienaho/descarga/STATA/{codigo}-Modulo{etiqueta}.zip"
            zip_path = carpeta / f"{codigo}-Modulo{etiqueta}.zip"
            if not zip_path.exists() or zip_path.stat().st_size == 0:
                print(f"Descargando {anio} módulo {etiqueta}...", flush=True)
                r = session.get(url, timeout=300)
                r.raise_for_status()
                zip_path.write_bytes(r.content)
            data = zip_path.read_bytes()
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                dta = [m for m in zf.namelist() if m.lower().endswith(".dta")]
                if not dta:
                    raise RuntimeError(f"El ZIP {zip_path.name} no contiene .dta")
                # el archivo principal del módulo (los ZIP también traen tablas auxiliares)
                if mod == 34:
                    # el ZIP contiene sumaria-YYYY.dta y sumaria-YYYY-12g.dta;
                    # usamos la sumaria anual estándar (sin sufijo -12g)
                    principal = [m for m in dta if Path(m).name.lower() == f"sumaria-{anio}.dta"]
                else:
                    principal = [
                        m for m in dta
                        if (mod == 1 and "-100.dta" in m.lower())
                        or (mod == 2 and "-200.dta" in m.lower())
                        or (mod == 3 and "-300.dta" in m.lower())
                        or (mod == 4 and "-400.dta" in m.lower())
                        or (mod == 5 and "-500.dta" in m.lower())
                    ]
                elegido = principal[0] if principal else dta[0]
                destino = carpeta / Path(elegido).name
                if not destino.exists():
                    destino.write_bytes(zf.read(elegido))
                filas.append({
                    "anio": anio,
                    "codigo_encuesta": codigo,
                    "modulo": etiqueta,
                    "nombre_modulo": MODULOS.get(mod, ""),
                    "url": url,
                    "archivo_zip": zip_path.name,
                    "archivo_dta": destino.name,
                    "bytes_zip": len(data),
                    "sha256_zip": _sha256(data),
                    "descargado_en": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                })
    df = pd.DataFrame(filas).drop_duplicates(subset=["anio", "modulo", "archivo_dta"])
    if manifest_path.exists():
        prev = pd.read_csv(manifest_path, dtype={"modulo": str})
        df = pd.concat([prev[~prev.set_index(["anio", "modulo", "archivo_dta"]).index.isin(
            df.set_index(["anio", "modulo", "archivo_dta"]).index)], df], ignore_index=True)
    df.sort_values(["anio", "modulo", "archivo_dta"]).to_csv(manifest_path, index=False)
    print(f"Manifiesto: {manifest_path} ({len(df)} archivos)")


if __name__ == "__main__":
    main()
