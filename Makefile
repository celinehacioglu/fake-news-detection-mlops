.PHONY: install ingest validate clean eda train lint test

install:
	pip install -e ".[dev]"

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

lint:
	ruff check .
	ruff format --check .

test:
	pytest -q
