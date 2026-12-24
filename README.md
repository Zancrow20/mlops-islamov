# Churn MLOps

![CI](https://github.com/Zancrow20/mlops-islamov/actions/workflows/ci.yml/badge.svg)

Сквозной MLOps-проект: воспроизводимый ML-пайплайн и продакшен-сервис предсказания оттока клиентов телеком-оператора (`churn`).

## Задача

Модель решает задачу бинарной классификации: предсказывает вероятность ухода клиента телеком-оператора (`churn_probability находится в отрезке от 0 до 1`) и выдаёт топ-5 объясняющих факторов, чтобы CRM и операторы колл-центра вовремя предлагали удержание клиентам с высоким риском оттока. Данные (`20 000` записей, доля оттока `~20.6%`, 10 признаков) генерируются локально с фиксированным `seed` из [`params.yaml`](params.yaml) для полной офлайн-воспроизводимости и управляемого дрейфа; паспорт датасета — в [`data/README.md`](data/README.md).

## Архитектура

Полный локальный прод-стенд описан в [`docker/docker-compose.yml`](docker/docker-compose.yml) (`name: churn-mlops`). Внутри сети Compose сервисы общаются по именам (`mlflow:5000`, `postgres:5432`, `minio:9000`, `api:8000`, `prometheus:9090`), пароли вынесены в локальный `.env` (шаблон — [`.env.example`](.env.example)).

```mermaid
flowchart LR
    Host["Хост (CRM / браузер / curl / src.train)"]

    subgraph Net["Внутренняя сеть Docker Compose (churn-mlops_default)"]
        API["api — FastAPI (churn-service:local)<br/>порт 8000 · 512M"]
        MLflow["mlflow — Tracking & Registry<br/>порт 5000 (--serve-artifacts) · 768M"]
        PG["postgres — PostgreSQL 16 Alpine<br/>порт 5432 · 256M"]
        MinIO["minio — S3 (Chainguard MinIO)<br/>порты 9000 / 9001 · 256M"]
        Init["minio-init (one-shot, Exited 0)<br/>бакеты mlflow и mlops · 128M"]
        Prom["prometheus — сбор /metrics и алерты<br/>порт 9090 · 512M"]
        Graf["grafana — авто-провижининг дашборда<br/>порт 3000 · 256M"]
    end

    ModelsVol[("Bind mount (ro)<br/>../models:/app/models")]
    PGVol[("Volume: pgdata")]
    MinIOVol[("Volume: miniodata")]
    PromVol[("Volume: promdata")]
    GrafVol[("Volume: grafanadata")]

    Host -->|"localhost:8000"| API
    Host -->|"localhost:5001 -> 5000"| MLflow
    Host -->|"localhost:9000 / 9001"| MinIO
    Host -->|"localhost:9090"| Prom
    Host -->|"localhost:3000"| Graf

    API -->|"HTTP http://mlflow:5000 (@champion)"| MLflow
    API -.->|"фолбэк при недоступности MLflow"| ModelsVol
    MLflow -->|"SQL postgres:5432"| PG
    MLflow -->|"S3 http://minio:9000 (s3://mlflow/)"| MinIO
    Init -->|"mc mb mlflow + mlops"| MinIO
    Prom -->|"scrape /metrics (10s)"| API
    Graf -->|"PromQL http://prometheus:9090"| Prom

    PG --- PGVol
    MinIO --- MinIOVol
    Prom --- PromVol
    Graf --- GrafVol
```

_Порт MLflow проброшен на хост как `5001:5000` (на macOS порт `5000` занят AirPlay Receiver). Проверка отказоустойчивости показала, что при остановке `mlflow` уже запущенный `api` продолжает отвечать из памяти, а `POST /reload` автоматически переключается на локальный `models/model.joblib` за `419 мс` (подробнее — [`docs/adr/001-registry-fallback.md`](docs/adr/001-registry-fallback.md))._

## Быстрый старт

### 1. Запуск готового образа одной строкой (GHCR)

```bash
docker run --rm -p 8000:8000 ghcr.io/zancrow20/mlops-islamov:1.1.0
```

_(Образ собран для `linux/amd64`; на Apple Silicon при необходимости добавьте `--platform linux/amd64`.)_

### 2. Полный стек в Docker Compose (`api` + `mlflow` + `postgres` + `minio` + `prometheus` + `grafana`)

```bash
git clone https://github.com/Zancrow20/mlops-islamov.git
cd mlops-islamov
cp .env.example .env               # при необходимости задайте свои пароли (без URL-символов : @ / ? # %)
make up                            # соберёт и поднимет весь стенд (~12 с)
curl -s localhost:8000/health | jq
curl -s -X POST localhost:8000/predict -H 'Content-Type: application/json' -d @examples/request.json | jq
```

После запуска доступны:

- API и Swagger UI: `http://localhost:8000/docs`
- MLflow UI / Registry: `http://localhost:5001`
- MinIO Console: `http://localhost:9001`
- Prometheus (Targets / Alerts): `http://localhost:9090`
- Grafana (`Churn Inference Service`): `http://localhost:3000`

### 3. Запуск из исходников (Python 3.11)

```bash
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
make install
make check                         # должно вывести environment: OK
dvc repro                          # воспроизведёт данные, обучение, метрики и сегментный gate
make serve                         # локальный FastAPI-сервис на порту 8000
```

## Модель

- **Алгоритм:** `LogisticRegression(C=0.05, max_iter=1000)` в едином `Pipeline` с препроцессором (`ColumnTransformer` в [`src/features.py`](src/features.py): медианный `SimpleImputer` + `StandardScaler` для числовых, `most_frequent` + `OneHotEncoder(handle_unknown="ignore")` для категориальных, `passthrough` для бинарных).
- **Обоснование выбора:** по итогам 12 прогонов в MLflow ([`reports/LEADERBOARD.md`](reports/LEADERBOARD.md), [`reports/EXPERIMENTS.md`](reports/EXPERIMENTS.md), скриншот [`reports/mlflow_compare.png`](reports/mlflow_compare.png)) линейная модель превзошла `GradientBoostingClassifier` (`ROC-AUC = 0.8059`) и `RandomForestClassifier` (`0.8017`), быстрее в инференсе и даёт точные локальные объяснения в `/explain`.
- **Метрики на отложенном тесте (`data/processed/test.csv`, `4 000` строк, [`reports/eval_metrics.json`](reports/eval_metrics.json)):**
  - **`ROC-AUC = 0.8075`** (общий quality gate `>= 0.75`);
  - **`PR-AUC = 0.5285`**;
  - **`F1 = 0.5356`** при пороге **`0.241`** (`val`: `ROC-AUC = 0.8088`, `Recall = 0.6893`, `Precision = 0.4444`, `F1 = 0.5404`).
- **Почему порог `0.241`:** при дисбалансе классов (`~20.6%` оттока) порог `0.5` пропускал `~72%` уходящих клиентов (`Recall = 0.2791`, `F1 = 0.3808`). Порог `0.241` подобран по максимуму `F1` на PR-кривой валидации — подробнее в [`docs/adr/002-classification-threshold.md`](docs/adr/002-classification-threshold.md).
- **Сегментное качество и карточка модели:** все 9 срезов (`contract_type`, `internet_service`, стаж) проходят сегментный gate `>= 0.70` для сегментов `> 200` объектов ([`reports/SEGMENTS.md`](reports/SEGMENTS.md); самый слабый сегмент — новички `0–12m`, `ROC-AUC = 0.7493`). Границы применимости и риски — в [`docs/model-card.md`](docs/model-card.md), регламент промоута/отката (`scripts/promote.py`) — в [`docs/model-promotion.md`](docs/model-promotion.md).

## Пайплайн

Воспроизводимый 5-стадийный пайплайн описан в [`dvc.yaml`](dvc.yaml) и зафиксирован в [`dvc.lock`](dvc.lock):

```text
generate (20 000 строк) -> prepare (очистка + сплит 70/10/20) -> validate (гейт схемы/пропусков)
    -> train (Pipeline + model.joblib) -> evaluate (общий gate >= 0.75 + сегментный gate >= 0.70)
```

- Все гиперпараметры, пути и пороги вынесены в [`params.yaml`](params.yaml) — для смены модели (`logreg` / `random_forest` / `gradient_boosting`) достаточно поменять `train.model` и запустить `dvc repro`.
- **DVC Remote:** S3-совместимый MinIO (`http://localhost:9000`, бакет `s3://mlops/churn`, настроен в [`.dvc/config`](.dvc/config)). Локальные ключи задаются вне Git в `.dvc/config.local`:

```bash
dvc remote modify --local minio access_key_id <MINIO_ROOT_USER>
dvc remote modify --local minio secret_access_key <MINIO_ROOT_PASSWORD>
dvc pull                           # скачать данные и модель для текущего коммита
dvc repro                          # пересчитать изменившиеся стадии пайплайна
```

## API

Инференс-сервис ([`src/service/app.py`](src/service/app.py), Pydantic-схемы в [`src/service/schemas.py`](src/service/schemas.py)) доступен на порту `8000` (`/docs`, `/redoc`, `/openapi.json`). Каждый ответ содержит заголовок `X-Request-ID`, который пробрасывается во все строки структурных логов.

### Эндпоинты

| Метод и путь          | Назначение                                                  | Тело запроса                 | Успешный ответ (`200 OK`)                                   |
| --------------------- | ----------------------------------------------------------- | ---------------------------- | ----------------------------------------------------------- |
| `GET /health`         | Проверка готовности процесса и модели                       | —                            | `status` (`ok`/`degraded`), `model_loaded`, `model_version` |
| `POST /predict`       | Прогноз оттока для одного клиента                           | `Customer`                   | `churn_probability`, `churn`, `threshold`, `model_version`  |
| `POST /predict/batch` | Батчевый прогноз (от `1` до `1000` клиентов)                | `{"items": [Customer, ...]}` | `predictions: [Prediction, ...]`, `count`                   |
| `POST /explain`       | Прогноз + топ-5 факторов, повлиявших на решение             | `Customer`                   | `Prediction` + `method`, `top_features`                     |
| `POST /reload`        | Перезагрузка модели из MLflow Registry / диска без рестарта | —                            | `status`, `previous_version`, `model_version`               |
| `GET /model/info`     | Метаданные модели (источник, версия, дата регистрации, SHA) | —                            | `ModelInfoResponse`                                         |
| `GET /metrics`        | Метрики сервиса и предсказаний в формате Prometheus         | —                            | `text/plain` (Prometheus exposition format)                 |

### Формат объекта `Customer`

| Поле                | Тип             | Обязательно | Допустимые значения / диапазон                                             |
| ------------------- | --------------- | :---------: | -------------------------------------------------------------------------- |
| `tenure_months`     | `int`           |     да      | `0..200`                                                                   |
| `monthly_charges`   | `float`         |     да      | `0..1000`                                                                  |
| `total_charges`     | `float \| null` |     нет     | `>= 0` (`null` заполняется медианой)                                       |
| `contract_type`     | `string`        |     да      | `"month-to-month"`, `"one_year"`, `"two_year"`                             |
| `internet_service`  | `string`        |     да      | `"fiber"`, `"dsl"`, `"none"`                                               |
| `payment_method`    | `string`        |     да      | `"electronic_check"`, `"mailed_check"`, `"bank_transfer"`, `"credit_card"` |
| `num_support_calls` | `int`           |     да      | `0..100`                                                                   |
| `has_tech_support`  | `int`           |     да      | `0` или `1`                                                                |
| `is_senior`         | `int`           |     да      | `0` или `1`                                                                |
| `avg_monthly_gb`    | `float`         |     да      | `0..5000`                                                                  |

Пример запроса — [`examples/request.json`](examples/request.json). Коды ответов: `200` (успех), `422` (ошибка валидации Pydantic — исправить запрос по `detail`), `500` (внутренняя ошибка, искать по `X-Request-ID`), `503` (модель не загружена).

**Производительность батча (100 клиентов):** последовательные `100 × POST /predict` занимают `0.841 s` (`~8.41 ms`/клиент), а один `POST /predict/batch` на 100 записей — `0.0049 s` (`~0.049 ms`/клиент, **ускорение ~172×** за счёт устранения HTTP/JSON/DataFrame-оверхеда и векторизации `X @ w` в BLAS).

## Мониторинг

### Мониторинг сервиса (Prometheus + Grafana + SLO)

- **Метрики (`GET /metrics`):** `prediction_requests_total`, `prediction_latency_seconds` (с корзиной `le="0.3"` под SLO), `prediction_probability`, `model_loaded`.
- **Алерты ([`monitoring/alerts.yml`](monitoring/alerts.yml)):** `ServiceDown` (`critical`, `30s`), `ModelNotLoaded` (`critical`, `2m`), `HighErrorRate` (`> 5%`, `critical`, `5m`), `HighLatencyP95` (`> 500 мс`, `warning`, `5m`), `ErrorBudgetBurningFast` (`14×` расхода бюджета SLO, `warning`, `15m`).
- **SLO и регламент:** SLO (`99%` запросов `/predict` быстрее `300 мс` за 30 дней) — [`docs/slo.md`](docs/slo.md); пошаговый runbook дежурного по каждому алерту и дрейфу — [`docs/runbook.md`](docs/runbook.md).
- **Дашборд Grafana** ([`monitoring/grafana/dashboards/churn-service.json`](monitoring/grafana/dashboards/churn-service.json), 6 панелей с авто-провижинингом) на двухфазном нагрузочном тесте (`POST /predict` по 1 клиенту → пауза 15 с → `POST /predict/batch` по 100 клиентов):

![Grafana Churn Inference Service Dashboard](reports/grafana_load_test.png)

| Показатель (Grafana, 2 фазы по 30 с)        | `POST /predict` (1 клиент) |    `POST /predict/batch` (100 клиентов) |
| ------------------------------------------- | -------------------------: | --------------------------------------: |
| Пиковый RPS / пропускная способность        |   `~62 req/s` (`62 кл./с`) |  **`~46 req/s` (`~4 600 кл./с`, ~74×)** |
| Latency на запрос (`p50` / `p95` / `p99`)   |   `2.5` / `4.8` / `6.5 ms` | `2.5` / `4.9` / `5.0 ms` (пик `7.2 ms`) |
| Latency в пересчёте на 1 клиента (`p95`)    |                  `~4.8 ms` |          **`~0.049 ms` (~98× быстрее)** |
| `Error Rate` / `SLO Error Budget Remaining` |              `0%` / `100%` |                           `0%` / `100%` |

_Оба эндпоинта укладываются в минимальную корзину гистограммы `le="0.005"` (`5 ms`), поэтому `histogram_quantile` даёт близкие `p50 ≈ 2.5 ms` и `p95 ≈ 4.8 ms` на запрос, при ~98× выигрыше батча на клиента._

### Мониторинг данных и модели (Evidently)

Команда `make drift` ([`src/monitoring/drift.py`](src/monitoring/drift.py)) сравнивает свежий срез (`fresh.csv --drift`, 5000 строк) с эталоном `data/processed/train.csv` и генерирует HTML-отчёт [`reports/drift.html`](reports/drift.html) и JSON-сводку [`reports/drift.json`](reports/drift.json) (порог `monitoring.drift_share: 0.3`):

- Обнаружен **`dataset_drift = true`** (`4/11 = 36.4%`): сместились `monthly_charges` (`58.11 → 75.73`, Wasserstein `0.8248`), `num_support_calls` (`1.09 → 1.70`, `0.5739`), `total_charges` (`0.4587`) и `internet_service` (оптика `41.9% → 58.4%`, Jensen-Shannon `0.1169`).
- **Влияние на модель:** `ROC-AUC` снизился с **`0.8075`** до **`0.7883`** (`−0.0192`), медиана `predict_proba` выросла с **`0.1429`** до **`0.2693`** (`+89%`), отток — с `20.6%` до `31.2%`. В срезе `internet_service = fiber` сдвиг `monthly_charges` ещё сильнее (`Wasserstein = 1.3617`).
- Контрольная проверка `train` vs `val` (`0/11` дрейфа) и таблица деградации на 4 срезах (`0% → 20% → 60% → 100%` дрейфа) — в [`reports/DRIFT.md`](reports/DRIFT.md) (`python scripts/drift_experiment.py`).

## Контейнеризация и релизы

- **Multi-stage Docker ([`docker/Dockerfile`](docker/Dockerfile)):** базовый `python:3.11-slim` зафиксирован по `sha256`-digest, минимальные зависимости в [`docker/requirements-service.txt`](docker/requirements-service.txt) (без DVC/Evidently/Prefect), непривилегированный пользователь `appuser` (`uid 10001`), встроенный `HEALTHCHECK` и [`.dockerignore`](.dockerignore). Размер образа сокращён с **`1.38 GB`** до **`162 MB`** (чистый инференс, в `8.5×`) / **`185 MB`** (с `mlflow-skinny` для Compose), контекст сборки — с `1.06 GB` до `< 1 MB` (подробнее — [`docs/adr/003-slim-docker-and-ci-sample.md`](docs/adr/003-slim-docker-and-ci-sample.md)).
- **Аудит безопасности (`docker scout cves`):** в рантайм-зависимостях критических и высоких CVE нет; 5 CVE в 3 транзитивных пакетах базового Debian/Python (`perl`, `wheel`, `jaraco-context`) разобраны и не применимы в рантайме.
- **CD и SemVer ([`.github/workflows/cd.yml`](.github/workflows/cd.yml)):** публикация в GHCR запускается по пушу аннотированного тега (`git tag -a v1.1.0 -m "..." && git push origin v1.1.0`), до публикации прогоняет гейт размера (`< 500 МБ`), smoke-тест контейнера (`/health`, `/predict`) и прикладывает SBOM (`sbom.spdx.json`). Откат кода сервиса — переключение на предыдущий неизменяемый тег GHCR (`1.0.0`); откат весов модели — переключение `@champion` в MLflow Registry и `POST /reload`.

## Разработка

### Полезные команды (`Makefile`)

```bash
make test                          # прогнать все 44 теста (pytest)
make lint                          # проверить стиль (ruff check src tests scripts)
make pipeline                      # воспроизвести DVC-пайплайн (dvc repro)
make drift                         # сгенерировать отчёт о дрейфе (Evidently)
make leaderboard                   # собрать таблицу прогонов из MLflow
make up / make down                # поднять / остановить Docker Compose стенд
make docker-build / make docker-run # собрать / запустить контейнер сервиса
pre-commit run --all-files         # прогнать локальные git-хуки вручную
```

### Тестирование и CI

- **Тесты (`44` теста):** [`tests/test_smoke.py`](tests/test_smoke.py), [`tests/test_data.py`](tests/test_data.py), [`tests/test_features.py`](tests/test_features.py), [`tests/test_model.py`](tests/test_model.py) (поведенческие, метаморфные, на утечку таргета и скорость), [`tests/test_api.py`](tests/test_api.py) (контракты FastAPI и `/metrics`), [`tests/test_monitoring.py`](tests/test_monitoring.py) (Evidently и сегментный gate).
- **CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)):** 3 параллельных job (`quality`, `pipeline` на `4 000` строках с комментарием метрик в PR, `docker` build-check), ветка `main` защищена обязательными проверками. Кэширование `.venv` через `actions/cache@v4` ускорило CI в `2.4×` (`1m 30s → 37s`). Блокировка мержа при падении поведенческого теста подтверждена в PR #18 ([`reports/ci_blocked_pr.png`](reports/ci_blocked_pr.png)).

### Документация и артефакты

- Архитектурные решения (ADR): [`001-registry-fallback.md`](docs/adr/001-registry-fallback.md), [`002-classification-threshold.md`](docs/adr/002-classification-threshold.md), [`003-slim-docker-and-ci-sample.md`](docs/adr/003-slim-docker-and-ci-sample.md)
- Карточка модели: [`docs/model-card.md`](docs/model-card.md) · Паспорт данных: [`data/README.md`](data/README.md)
- SLO: [`docs/slo.md`](docs/slo.md) · Runbook: [`docs/runbook.md`](docs/runbook.md) · Промоут моделей: [`docs/model-promotion.md`](docs/model-promotion.md)
- Отчёты: [`EXPERIMENTS.md`](reports/EXPERIMENTS.md), [`LEADERBOARD.md`](reports/LEADERBOARD.md), [`SEGMENTS.md`](reports/SEGMENTS.md), [`DRIFT.md`](reports/DRIFT.md), [`drift.html`](reports/drift.html)
- Ответы на контрольные вопросы курса: [`docs/ANSWERS.md`](docs/ANSWERS.md)

### Правила проекта

1. **Никаких абсолютных путей** — только `src.config.resolve()`.
2. **Никаких магических чисел в коде** — все параметры в `params.yaml`.
3. **Данные и модели не коммитятся в Git** (в `.gitignore`, версионируются через DVC).
4. **Секреты — только через переменные окружения** (`.env` в `.gitignore`, шаблон в `.env.example`).
5. **Изменения в `main` — только через ветки и Pull Request.**
