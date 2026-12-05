.PHONY: install pipeline ingest validate clean eda train ablation external evaluate \
        serve ui docker simulate drift mlflow lint test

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

# --- Serving ----------------------------------------------------------------
serve:               ## API on http://localhost:8000 (interactive docs at /docs)
	uvicorn fakenews.serving.api:app --reload

ui:                  ## web interface on http://localhost:8501
	streamlit run app/streamlit_app.py

docker:              ## API and web interface in containers
	docker compose up --build

# --- Operations -------------------------------------------------------------
simulate:            ## replay 300 unseen articles against the running API
	python -m fakenews.monitoring.simulate data/external/gossipcop.parquet --rows 300

drift:               ## check the API's prediction log for data drift
	python -m fakenews.monitoring.drift

mlflow:              ## experiment tracking UI on http://localhost:5000
	mlflow ui --backend-store-uri sqlite:///mlflow.db

# --- Development ------------------------------------------------------------
lint:
	ruff check .
	ruff format --check .

test:
	pytest -q
