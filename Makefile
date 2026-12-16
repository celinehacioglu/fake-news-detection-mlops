# This file groups all the commands in the project under short names. 
# Instead of typing out the full commands, simply type “make” followed by the command name. 
# “make install” installs the necessary packages, and “make pipeline” runs the entire pipeline. 
# Each step can also be run individually, for example, “make train” or “make evaluate”. “make serve” starts the API,
# “make ui” starts the web interface, and “make docker” starts both together in Docker. “make simulate” and “make drift” test the drift monitor, 
# and “make mlflow” displays the experiment logs. “make lint” and “make test” also check the code quality and tests.


.PHONY: install pipeline ingest validate clean eda train ablation external evaluate \
        serve ui docker simulate drift mlflow lint test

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
simulate:            
	python -m fakenews.monitoring.simulate data/external/gossipcop.parquet --rows 300

drift:              
	python -m fakenews.monitoring.drift

mlflow:             
	mlflow ui --backend-store-uri sqlite:///mlflow.db

# Development
lint:
	ruff check .
	ruff format --check .

test:
	pytest -q
