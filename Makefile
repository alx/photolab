.PHONY: help venv test lint camera site serve clean

PY := .venv/bin/python
PIP := .venv/bin/pip

help:
	@echo "make venv     create .venv and install (editable, with dev extras)"
	@echo "make test     run the unit suite (no camera needed)"
	@echo "make camera   run the hardware tests (needs an open shutter)"
	@echo "make lint     ruff check"
	@echo "make site     rebuild docs/web/index.html from docs/web/pairs/"
	@echo "make serve    rebuild, then serve the site on :8017"
	@echo "make clean    remove caches and the venv"

venv:
	uv venv --python 3.13 .venv
	uv pip install --python $(PY) -e ".[dev]"

test:
	$(PY) -m pytest -q

camera:
	$(PY) -m pytest -q -m camera

lint:
	.venv/bin/ruff check src tests docs

site:
	$(PY) docs/web/build.py

serve: site
	@echo "serving http://localhost:8017/"
	$(PY) -m http.server 8017 --directory docs/web

clean:
	rm -rf .venv .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
