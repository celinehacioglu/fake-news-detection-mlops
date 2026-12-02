.PHONY: install ingest validate clean eda train mlflow lint test

install:             ## exact versions from requirements.txt, then this package
	pip install -r requirements.txt
	pip install --no-deps -e .

# --- Pipeline ---------------------------------------------------------------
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

# --- Operations -------------------------------------------------------------
mlflow:              ## experiment tracking UI on http://localhost:5000
	mlflow ui --backend-store-uri sqlite:///mlflow.db

# --- Development ------------------------------------------------------------
lint:
	ruff check .
	ruff format --check .

test:
	pytest -q
