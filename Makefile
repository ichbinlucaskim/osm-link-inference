.PHONY: install data lint typecheck test clean

install:
	pip install -e ".[dev]"

data:
	python scripts/download_data.py

lint:
	python -m ruff check src scripts tests

typecheck:
	python -m mypy

test:
	python -m pytest

clean:
	rm -rf .mypy_cache .ruff_cache .pytest_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	find . -type d -name "*.egg-info" -prune -exec rm -rf {} +
