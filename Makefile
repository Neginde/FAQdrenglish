.PHONY: install dev test lint format run build-index clean check

install:
pip install -e ".[dev]"

dev:
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

run:
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 2

test:
pytest -v

lint:
ruff check app tests

format:
ruff format app tests

build-index:
python -m app.scripts.build_index

clean:
find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
rm -rf .pytest_cache .ruff_cache .mypy_cache

check: lint test
