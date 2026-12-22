PY := .venv/bin/python
.PHONY: setup download prep eda train report pipeline test notebooks clean

setup:
	uv venv --python 3.12 .venv
	uv pip install --python $(PY) -r requirements.txt

download:
	$(PY) -m src.descargar_enaho --desde 2022 --hasta 2025

prep:
	$(PY) -m src.preparar_datos --desde 2022 --hasta 2025

eda:
	$(PY) -m src.eda

train:
	$(PY) -m src.entrenar_modelos

report:
	$(PY) -m src.generar_informe

pipeline:
	$(PY) -m src.run_pipeline --skip-download

test:
	$(PY) -m pytest -q

notebooks:
	$(PY) -m src.generar_notebooks

clean:
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +
