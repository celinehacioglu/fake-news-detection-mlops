.PHONY: install pipeline ingest validate clean eda train ablation external evaluate \
        mlflow lint test

install:             ## exact versions from requirements.txt, then this package
	pip install -r requirements.txt
	pip install --no-deps -e .

# --- Pipeline ---------------------------------------------------------------
pipeline:            ## run every stage that is out of date
	dvc repro

ingest:
	python -m fakenews.data.ingest

validate:
	python -m fakenews.data.validate

clean:
	python -m fakenews.data.clean

eda:
	python -m fakenews.analysis.eda

train:
	python -m fakenews.models.train

ablation:
	python -m fakenews.analysis.ablation

external:
	python -m fakenews.data.external

evaluate:
	python -m fakenews.models.evaluate

# --- Operations -------------------------------------------------------------
mlflow:              ## experiment tracking UI on http://localhost:5000
	mlflow ui --backend-store-uri sqlite:///mlflow.db

# --- Development ------------------------------------------------------------
lint:
	ruff check .
	ruff format --check .

test:
	pytest -q
