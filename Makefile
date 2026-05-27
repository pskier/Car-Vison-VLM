.PHONY: help install lint format typecheck test clean docker-up docker-down docker-logs ci

SERVICES := ai-engine backend-api scraper-service frontend

help: ## list all targets
	@echo "Available targets:"
	@echo "  install     - install all service dependencies"
	@echo "  lint        - ruff check all services"
	@echo "  format      - ruff format all Python files"
	@echo "  typecheck   - mypy type checking"
	@echo "  test        - run all tests with coverage"
	@echo "  docker-up   - start full stack with GPU"
	@echo "  docker-down - stop all containers"
	@echo "  docker-logs - tail logs"
	@echo "  ci          - full CI pipeline (local)"
	@echo "  clean       - remove cache artifacts"

install: ## install all service dependencies
	uv pip install -r services/ai-engine/requirements.txt
	uv pip install -r services/backend-api/requirements.txt
	uv pip install -r services/frontend/requirements.txt
	uv pip install -r services/scraper-service/requirements.txt

lint: ## ruff check all services
	ruff check services/ --fix --show-fixes
	ruff check tests/

format: ## ruff format all Python files
	ruff format services/ tests/

typecheck: ## mypy type checking
	mypy services/ --strict --ignore-missing-imports

test: ## run all tests with coverage
	python -m pytest tests/ services/*/tests/ -v --cov=services --cov-report=term-missing --junitxml=reports/junit.xml

test-quick: ## fast tests (no integration)
	python -m pytest tests/ services/*/tests/ -v -m "not integration"

docker-up: ## start full stack with GPU
	docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build -d

docker-down: ## stop all containers
	docker compose down -v

docker-logs: ## tail logs
	docker compose logs -f

ci: lint format typecheck test ## full CI pipeline (local)

clean: ## remove cache artifacts
	if exist services rmdir /s /q services\__pycache__ 2>nul
	if exist .pytest_cache rmdir /s /q .pytest_cache 2>nul
	if exist .mypy_cache rmdir /s /q .mypy_cache 2>nul
	if exist .ruff_cache rmdir /s /q .ruff_cache 2>nul
	if exist reports rmdir /s /q reports 2>nul
