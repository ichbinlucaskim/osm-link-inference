.PHONY: install data lint typecheck test clean reproduce

install:
	pip install -e ".[dev]"

data:
	python scripts/download_data.py

# Full leakage-safe pipeline -> the 3-tier result table (ADR-0026). Deterministic:
# seed 42 (conf/{split,train,seal}.yaml) + dated/MD5-pinned data (conf/data.yaml, ADR-0003).
# Needs the [ml] extra + pyg-lib on an ACTIVE venv (the recipe calls bare `python`).
# See the README "Reproduce" section. Training steps are LONG and stream per-epoch logs.
reproduce:
	@echo ">> [1/3] DATA — fetch pinned, MD5-verified OSM extracts (conf/data.yaml, ADR-0003)"
	python scripts/download_data.py
	@echo ">> [2/3] FAST (torch-free, ~minutes): graph -> gate -> split -> negatives -> features -> .pt"
	python scripts/build_graph.py
	python scripts/run_gate.py
	python scripts/run_split.py
	python scripts/run_message_split.py
	python scripts/run_negative_sampling.py
	python scripts/run_features.py
	python scripts/build_pyg_data.py
	@echo ">> [3/3] LONG — training streams per-epoch logs (watch, don't poll): SAGE + SEAL, both cities"
	python scripts/train.py --city calgary
	python scripts/train.py --city edmonton
	python scripts/train_seal.py --city calgary
	python scripts/train_seal.py --city edmonton
	@echo ">> RESULT — the 3-tier table (raw_dist | stretch | SAGE | SEAL), per city:"
	python scripts/eval_encoder_lift.py --city calgary
	python scripts/eval_encoder_lift.py --city edmonton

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
