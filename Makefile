.PHONY: install-cpu install-dev test test-study4 lint verify-locks reproduce-study4 build-anonymous

PYTHON ?= .venv/bin/python
PYTEST ?= .venv/bin/pytest
RUFF ?= .venv/bin/ruff
VTE ?= .venv/bin/vte

install-cpu:
	uv venv --python 3.11 .venv
	uv pip install --python $(PYTHON) -r requirements-analysis.txt
	uv pip install --python $(PYTHON) --no-deps -r requirements-code.txt
	uv pip install --python $(PYTHON) --no-deps -e .

install-dev: install-cpu
	uv pip install --python $(PYTHON) -r requirements-dev.txt

test:
	$(PYTEST) -m "not models and not data and not datasets"

test-study4:
	$(PYTEST) -q tests/test_study4_*.py tests/test_naming.py tests/test_frozen.py

lint:
	$(RUFF) check src/ tests/ scripts/

verify-locks:
	$(VTE) study4 verify-locks

reproduce-study4:
	$(VTE) study4 closeout --out results_reproduced/study4/gate --compare-frozen results/study4/gate
	$(VTE) study4 evaluate --out results_reproduced/study4/gate_eval --compare-frozen results/study4/gate

build-anonymous:
	$(PYTHON) scripts/build_release.py --skip-runs-tar
