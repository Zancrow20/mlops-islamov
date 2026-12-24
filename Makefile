# Будет расти по ходу курса. Правило: команду, которую приходится
# вспоминать по истории терминала, оформляем целью здесь.
.PHONY: help install check data prepare train eval test lint pipeline leaderboard mlflow serve docker-build docker-run up down drift

PY := python

help:            ## Показать список команд
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS=":.*?## "}; {printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'

install:         ## Установить зависимости
	$(PY) -m pip install -U pip
	$(PY) -m pip install -r requirements.txt -r requirements-dev.txt

check:           ## Проверить окружение
	$(PY) -m src.smoke_check

data:            ## Сгенерировать сырой датасет
	$(PY) -m src.data.generate

prepare:         ## Подготовить train/val/test
	$(PY) -m src.data.prepare

train:           ## Обучить модель
	$(PY) -m src.train

eval:            ## Проверить модель на тесте и применить порог качества
	$(PY) -m src.evaluate

test:            ## Прогнать тесты
	pytest

lint:            ## Проверить стиль
	ruff check src tests scripts

pipeline: 		## Воспроизвести пайплайн
	dvc repro

leaderboard:     ## Собрать таблицу лидеров из MLflow
	$(PY) scripts/leaderboard.py

serve:           ## Запустить сервис локально
	uvicorn src.service.app:app --host 0.0.0.0 --port 8000 --reload

mlflow:          ## Запустить MLflow UI/Registry на порту 5001
	mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts --host 127.0.0.1 --port 5001

docker-build:    ## Собрать Docker-образ сервиса
	docker build -f docker/Dockerfile -t churn-service:local .

docker-run:      ## Запустить контейнер с монтированием models/ (ro)
	docker run --rm -p 8000:8000 -v $(PWD)/models:/app/models:ro churn-service:local

up:              ## Поднять локальный прод-стенд (docker compose)
	docker compose --env-file .env -f docker/docker-compose.yml up -d --build

down:            ## Погасить стенд (тома сохраняются)
	docker compose --env-file .env -f docker/docker-compose.yml down

drift:           ## Отчёт о дрейфе данных и модели (Evidently)
	$(PY) -m src.data.generate --drift --out data/raw/fresh.csv --n 5000
	$(PY) -m src.monitoring.drift --current data/raw/fresh.csv
