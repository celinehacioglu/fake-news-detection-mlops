.PHONY: install ingest validate clean eda lint test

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

lint:
	ruff check .
	ruff format --check .

test:
	pytest -q
