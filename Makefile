.PHONY: install ingest validate lint test

install:
	pip install -e ".[dev]"

ingest:
	python -m fakenews.data.ingest

validate:
	python -m fakenews.data.validate

lint:
	ruff check .
	ruff format --check .

test:
	pytest -q
