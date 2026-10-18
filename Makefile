.PHONY: help install lint format typecheck test clean docker-up docker-down docker-logs ci

help:
	@echo "Available targets:"
	@echo "  install     - install all service + dev dependencies (local)"
	@echo "  lint        - ruff check all services"
	@echo "  format      - ruff format all Python files"
	@echo "  typecheck   - mypy type checking"
	@echo "  test        - run all tests with coverage"
	@echo "  docker-up   - start full stack with GPU"
	@echo "  docker-down - stop all containers"
	@echo "  docker-logs - tail logs"
	@echo "  ci          - full CI pipeline (lint + format + typecheck + test)"
	@echo "  clean       - remove cache artifacts"

install:
	pip install -r services/ai-engine/requirements.txt
	pip install -r services/backend-api/requirements.txt
	pip install -r services/frontend/requirements.txt
	pip install -r services/scraper-service/requirements.txt
	pip install -r tests/requirements.txt
	pip install ruff mypy pytest pytest-cov pytest-asyncio httpx

lint:
	ruff check services/ --fix --show-fixes
	ruff check tests/ --fix --show-fixes

format:
	ruff format services/ tests/

typecheck:
	mypy services/ --strict --ignore-missing-imports

test:
	python -m pytest tests/ services/*/tests/ -v --cov=services --cov-report=term-missing --junitxml=reports/junit.xml

test-quick:
	python -m pytest tests/ services/*/tests/ -v -m "not integration"

docker-up:
	docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build -d

docker-down:
	docker compose down

docker-logs:
	docker compose logs -f

ci: lint format typecheck test

clean:
	if exist services\__pycache__ (rmdir /s /q services\__pycache__)
	if exist .pytest_cache (rmdir /s /q .pytest_cache)
	if exist .mypy_cache (rmdir /s /q .mypy_cache)
	if exist .ruff_cache (rmdir /s /q .ruff_cache)
	if exist reports (rmdir /s /q reports)
