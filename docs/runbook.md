# Runbook инференс-сервиса (`churn-api`)

Инструкция дежурного по каждому алерту из [`monitoring/alerts.yml`](../monitoring/alerts.yml).

---

## ServiceDown (`severity: critical`)

**Условие:** `up{job="churn-api"} == 0` в течение `30s`. Prometheus не может достучаться до `api:8000/metrics`.

- **Как проверить:**
  ```bash
  docker compose --env-file .env -f docker/docker-compose.yml ps -a
  curl -si http://localhost:8000/health
  ```
- **Что смотреть:**
  - Статус контейнера `api` (`Exited`, `Restarting`, OOMKilled — `Exit 137` в `docker inspect churn-mlops-api-1`).
  - Последние логи перед падением: `docker compose --env-file .env -f docker/docker-compose.yml logs --tail=100 api`.
  - Использование памяти/CPU: `docker stats --no-stream`.
- **Что сделать:**
  1. Если контейнер остановлен или завис — перезапустить: `docker compose --env-file .env -f docker/docker-compose.yml restart api`.
  2. Если OOMKilled (`137`) — проверить аномальные батчи в логах и при необходимости временно увеличить `deploy.resources.limits.memory` для `api`.
  3. Если падение началось сразу после релиза нового образа — откатиться на предыдущий стабильный тег из GHCR (см. раздел «Релизы» в `README.md`).
- **Кого звать:** DevOps / SRE (инфраструктура и Docker), при падении в коде сервиса — Backend / ML Engineer.

---

## ModelNotLoaded (`severity: critical`)

**Условие:** `model_loaded == 0` в течение `2m`. Процесс FastAPI жив, но модель не загружена — все запросы `/predict` и `/predict/batch` возвращают `503 Service Unavailable`.

- **Как проверить:**
  ```bash
  curl -s http://localhost:8000/health | jq
  curl -s http://localhost:8000/model/info | jq
  ```
- **Что смотреть:**
  - Логи старта и загрузки модели: `docker compose --env-file .env -f docker/docker-compose.yml logs --tail=100 api`.
  - Доступность MLflow Registry (`http://localhost:5001`) и наличие алиаса `@champion` у `churn-classifier`.
  - Наличие локального фолбэка `models/model.joblib` в смонтированном томе (`docker compose ... exec api ls -la /app/models`).
  - Не упала ли проверка сигнатуры (`SignatureMismatchError` — намеренно блокирует загрузку несовместимой модели!).
- **Что сделать:**
  1. Если пропал алиас `@champion` или MLflow был временно недоступен без локального файла — восстановить алиас `@champion` в MLflow UI на проверенную версию и вызвать `curl -s -X POST http://localhost:8000/reload | jq`.
  2. Если поймана `SignatureMismatchError` — перевесить `@champion` на предыдущую совместимую версию модели и вызвать `POST /reload` (не обходить проверку сигнатуры!).
  3. Убедиться, что `GET /health` вернул `"model_loaded": true`.
- **Кого звать:** ML Engineer (ответственный за Model Registry и пайплайн обучения).

---

## HighErrorRate (`severity: critical`)

**Условие:** доля ошибок (`status="error"`) > `5%` за последние `5m`, держится `5m`.

> **Обоснование порога 5%:**
> - **Почему не 1%:** при низком трафике (1–5 req/s) 1–2 случайных сбоя или момент перезагрузки дают 1–2% ошибок и вызывают ложные срабатывания (alert fatigue).
> - **Почему не 20%:** отказ каждого пятого запроса — уже серьёзная авария для бизнеса; ждать 20% значит реагировать слишком поздно.
> - **5% за 5 минут** отсекает единичные всплески, но оперативно ловит системную проблему.

- **Как проверить:**
  - Открыть панель **Error Rate** в Grafana (`http://localhost:3000`) и `http://localhost:9090/alerts`.
  - Выполнить тестовый запрос с эталонным телом:
    ```bash
    curl -si -X POST http://localhost:8000/predict -H 'Content-Type: application/json' -d @examples/request.json
    ```
- **Что смотреть:**
  - Логи `api` с кодами `500` / `503`, сгруппированные по `X-Request-ID`:
    `docker compose --env-file .env -f docker/docker-compose.yml logs --tail=200 api | grep -E "ERROR|WARNING|-> 5"`
  - Состояние `model_loaded` (не связан ли всплеск ошибок с `503`).
- **Что сделать:**
  1. Если идут `503` — действовать по разделу **ModelNotLoaded**.
  2. Если идут `500` из-за новой модели (несовместимые признаки / NaN) — откатить `@champion` на прошлую версию в MLflow Registry и вызвать `POST /reload`.
  3. Если `500` вызваны багом нового релиза сервиса — откатить Docker-образ на предыдущий тег GHCR.
- **Кого звать:** ML Engineer + Backend Engineer; при массовых ошибках клиентов — уведомить Product Owner / поддержку CRM.

---

## HighLatencyP95 (`severity: warning`)

**Условие:** `p95` времени ответа (`prediction_latency_seconds`) > `500 мс` за `5m`, держится `5m`.

- **Как проверить:**
  - Открыть панель **Latency p50 / p95 / p99** и **RPS by Endpoint** в Grafana (`http://localhost:3000`) — проверить, просел одиночный `predict` или тяжёлые `predict_batch`.
- **Что смотреть:**
  - Загрузку CPU и памяти контейнера `api`: `docker stats --no-stream`.
  - Размеры приходящих батчей и время ответа в логах `api` (`POST /predict/batch -> 200 за ... мс`).
  - Не сменилась ли модель на более тяжёлую (например, большой `RandomForest` вместо `LogisticRegression` — проверить `GET /model/info`).
- **Что сделать:**
  1. Если причину дают крупные батчи (`max_length=1000`) вперемешку с онлайн-запросами — разделить онлайн-инференс и батч-воркеры или ограничить размер батча.
  2. Если контейнер упирается в лимит CPU (`1.0` core) — увеличить лимит CPU или масштабировать число реплик `api` за балансировщиком.
  3. Если деградация появилась после промоута тяжёлой модели — откатить `@champion` на быструю модель (`logreg`) и вызвать `POST /reload`.
- **Кого звать:** ML Engineer (профилирование модели), при нехватке ресурсов — DevOps / SRE.

---

## ErrorBudgetBurningFast (`severity: warning`) и исчерпание бюджета SLO

**Условие:** доля запросов `POST /predict` медленнее `300 мс` за `1h` превышает `14%` (`14 × 1%` бюджета) в течение `15m`. При таком темпе месячный бюджет ошибок (см. [`docs/slo.md`](slo.md)) сгорит за ~2 суток.

- **Как проверить:**
  - Открыть панель **SLO Error Budget Remaining** и **Latency p50 / p95 / p99** в Grafana.
  - Проверить историю деплоев (последние теги GHCR) и смену версий модели в MLflow Registry.
- **Что смотреть:**
  - Соотношение `predict` медленнее `300 мс`, логи медленных запросов (`> 300 мс`), `docker stats` контейнера `api`.
- **Что сделать:**
  1. Найти источник роста latency (как в разделе **HighLatencyP95**) и устранить его (откат тяжёлой модели / релиза или добавление ресурсов).
  2. **Если бюджет ошибок исчерпан полностью (остаток `0%`):**
     - ввести **заморозку продуктовых релизов (feature freeze)** для `churn-api`;
     - все задачи команды переключить на надёжность и оптимизацию latency, пока скорость расхода бюджета не вернётся ниже `1×` и остаток не восстановится.
- **Кого звать:** Tech Lead / ML Engineer + Product Owner (для согласования заморозки фич-релизов).
