PY ?= python
.PHONY: install lint types test check run samples clean

install:
	$(PY) -m pip install -r requirements-dev.txt

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

format:
	$(PY) -m ruff format .
	$(PY) -m ruff check --fix .

types:
	$(PY) -m mypy core engines reports database discovery app

test:
	$(PY) -m pytest

check: lint types test

run:
	$(PY) -m streamlit run app/main.py

samples:
	$(PY) sample_data/make_samples.py

clean:
	rm -rf .mypy_cache .ruff_cache .pytest_cache
