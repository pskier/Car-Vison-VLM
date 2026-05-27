.PHONY: help install lint format typecheck test clean docker-up docker-down

PYTHON := python3.12
SERVICES := ai-engine backend-api scraper-service frontend

help: ## list all targets
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

install: ## install all service dependencies
	$(foreach svc,$(SERVICES),\
		uv pip install -r services/$(svc)/requirements.txt;)

lint: ## ruff check all services
	ruff check services/ --fix --show-fixes
	ruff check tests/

format: ## ruff format all Python files
	ruff format services/ tests/

typecheck: ## mypy type checking
	mypy services/ --strict --ignore-missing-imports

test: ## run all tests with coverage
	python -m pytest tests/ services/*/tests/ \
		-v --cov=services --cov-report=term-missing \
		--junitxml=reports/junit.xml

test-quick: ## fast tests (no integration)
	python -m pytest tests/ services/*/tests/ \
		-v -m "not integration"

docker-up: ## start full stack with GPU
	docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build -d

docker-down: ## stop all containers
	docker compose down -v

docker-logs: ## tail logs
	docker compose logs -f

ci: lint format typecheck test ## full CI pipeline (local)

clean: ## remove cache artifacts
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null
	find . -type d -name ".mypy_cache" -exec rm -rf {} + 2>/dev/null
	rm -rf .coverage reports/
