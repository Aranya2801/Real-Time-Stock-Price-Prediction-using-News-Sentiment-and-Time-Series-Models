.PHONY: help up down restart logs build clean test lint format \
        db-init data-download data-process features-build \
        train-all train-lstm train-tft train-nbeats train-ensemble \
        backtest jupyter

SHELL := /bin/bash
CYAN := \033[0;36m
GREEN := \033[0;32m
NC := \033[0m

help:
	@echo "$(CYAN)QuantAI Platform — Available Commands$(NC)"
	@echo ""
	@echo "$(GREEN)Docker:$(NC)"
	@echo "  make up                Start all services"
	@echo "  make down              Stop all services"
	@echo "  make logs              Follow logs"
	@echo "  make build             Build Docker images"
	@echo ""
	@echo "$(GREEN)Data:$(NC)"
	@echo "  make data-download     Download all datasets"
	@echo "  make data-process      Run preprocessing pipeline"
	@echo "  make features-build    Compute 200+ technical features"
	@echo ""
	@echo "$(GREEN)ML Training:$(NC)"
	@echo "  make train-all         Train full 9-model ensemble"
	@echo "  make train-lstm        Train LSTM model only"
	@echo "  make train-tft         Train Temporal Fusion Transformer"
	@echo "  make train-nbeats      Train N-BEATS model"
	@echo ""
	@echo "$(GREEN)Operations:$(NC)"
	@echo "  make backtest SYMBOL=AAPL STRATEGY=ensemble_signal"
	@echo "  make test              Run test suite"
	@echo "  make lint              Run linters"

up:
	docker-compose up -d
	@echo "$(GREEN)✅ Services started: Dashboard http://localhost:3000 | API http://localhost:8000/docs$(NC)"

down:
	docker-compose down

restart:
	docker-compose restart

logs:
	docker-compose logs -f --tail=100

build:
	docker-compose build --no-cache

clean:
	docker-compose down -v --remove-orphans
	docker system prune -f

data-download:
	python data/scripts/download_datasets.py --all

data-process:
	python data/processing/preprocess_pipeline.py

features-build:
	python ml/features/build_features.py --symbols-file configs/symbols.yaml

train-all: train-lstm train-tft train-nbeats train-ensemble

train-lstm:
	python ml/training/train_lstm.py --epochs 50 --batch-size 64

train-tft:
	python ml/training/train_tft.py --epochs 30 --batch-size 32

train-nbeats:
	python ml/training/train_nbeats.py --epochs 50 --batch-size 64

train-ensemble:
	python ml/training/train_ensemble.py

backtest:
	python scripts/run_backtest.py --symbol $(SYMBOL) --strategy $(STRATEGY)

test:
	pytest tests/ -v --tb=short -n auto

test-cov:
	pytest tests/ --cov=backend --cov=ml --cov-report=html --cov-report=term-missing --cov-fail-under=80

lint:
	ruff check backend/ ml/ scripts/
	cd frontend && npm run lint

format:
	black backend/ ml/ scripts/
	ruff check backend/ ml/ scripts/ --fix

jupyter:
	jupyter lab --ip=0.0.0.0 --port=8888 --no-browser notebooks/
