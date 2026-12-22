"""Ejecuta el pipeline completo: descarga → preparación → EDA → modelos → informe.

Uso:
    python -m src.run_pipeline
    python -m src.run_pipeline --skip-download
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time

PASOS = [
    ("Descarga ENAHO", ["-m", "src.descargar_enaho", "--desde", "2022", "--hasta", "2025"], "download"),
    ("Preparación de datos", ["-m", "src.preparar_datos", "--desde", "2022", "--hasta", "2025"], "prep"),
    ("Análisis exploratorio", ["-m", "src.eda"], "eda"),
    ("Entrenamiento y evaluación", ["-m", "src.entrenar_modelos"], "train"),
    ("Informe", ["-m", "src.generar_informe"], "report"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    for nombre in ["download", "prep", "eda", "train", "report"]:
        ap.add_argument(f"--skip-{nombre}", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    for titulo, cmd, flag in PASOS:
        if getattr(args, f"skip_{flag}"):
            print(f"→ {titulo}: omitido", flush=True)
            continue
        print(f"→ {titulo}...", flush=True)
        subprocess.run([sys.executable, *cmd], check=True)
    print(f"Pipeline completo en {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
