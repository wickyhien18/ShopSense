.PHONY: help up down logs migrate seed reset run test lint fmt check

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'

up: ## start postgres + redis
	docker compose up -d --wait

down: ## stop services (keeps data)
	docker compose down

logs: ## tail service logs
	docker compose logs -f --tail=50

migrate: ## apply database migrations
	uv run alembic upgrade head

seed: ## load synthetic demo data
	uv run python -m scripts.seed

reset: ## wipe and reseed demo data
	uv run python -m scripts.seed --reset

run: ## run the API with reload
	uv run uvicorn app.main:app --reload

test: ## run tests
	uv run pytest -q

lint: ## lint
	uv run ruff check .

fmt: ## format
	uv run ruff format .

check: lint test ## what CI should run
