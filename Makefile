.PHONY: install test lint benchmark serve

install:
	pip install -e ".[dev]"

test:
	pytest

lint:
	ruff check . && ruff format --check .

benchmark:
	python -m rtfraud benchmark --out docs --model-dir artifacts/model

serve:
	python -m rtfraud serve --model-dir artifacts/model
