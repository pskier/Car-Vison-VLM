.PHONY: help install lint format typecheck test up up-gpu down logs benchmark clean ci

help:
	@echo "  install    - zależności lokalne (CPU: testy, lint)"
	@echo "  lint       - ruff check"
	@echo "  format     - ruff format"
	@echo "  typecheck  - mypy"
	@echo "  test       - pytest (testy CPU, bez GPU)"
	@echo "  up-gpu     - stack z GPU (docker compose + nvidia)"
	@echo "  down       - zatrzymaj kontenery (down -v kasuje także bazę)"
	@echo "  benchmark  - benchmark na dataset/test.csv (wymaga działającego stacka)"
	@echo "  ci         - lint + format --check + typecheck + test"

install:
	pip install -r services/backend-api/requirements.txt
	pip install -r services/scraper-service/requirements.txt
	pip install -r tests/requirements.txt
	pip install ruff mypy pytest pytest-cov

lint:
	ruff check services tests scripts

format:
	ruff format services tests scripts

typecheck:
	mypy services/backend-api/src services/ai-engine/src --ignore-missing-imports

test:
	python -m pytest tests -v

up:
	docker compose up --build -d

up-gpu:
	docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build -d

down:
	docker compose down

logs:
	docker compose logs -f

benchmark:
	python tests/run_benchmark.py

ci: lint
	ruff format --check services tests scripts
	$(MAKE) typecheck
	$(MAKE) test

clean:
	python -c "import pathlib,shutil; [shutil.rmtree(p, ignore_errors=True) for p in pathlib.Path('.').rglob('__pycache__')]; [shutil.rmtree(d, ignore_errors=True) for d in ('.pytest_cache','.mypy_cache','.ruff_cache')]"
