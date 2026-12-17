# Short names for the project commands. For example, "make pipeline" runs the whole pipeline
# and "make serve" starts the API.

.PHONY: install pipeline ingest validate clean eda train ablation external evaluate \
        serve ui docker drift mlflow lint test

install:             
	pip install -r requirements.txt
	pip install --no-deps -e .

# Pipeline
pipeline:            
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

# Serving 
serve:               
	uvicorn fakenews.serving.api:app --reload

ui:                
	streamlit run app/streamlit_app.py

docker:             
	docker compose up --build

# Operations 
drift:              
	python -m fakenews.monitoring.drift

mlflow:             
	mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001

# Development
lint:
	ruff check .
	ruff format --check .

test:
	pytest -q
