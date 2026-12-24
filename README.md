# Churn MLOps

![CI](https://github.com/Zancrow20/mlops-islamov/actions/workflows/ci.yml/badge.svg)

Сквозной учебный MLOps-проект: воспроизводимый ML-пайплайн и сервис предсказания оттока клиентов телеком-оператора (`churn`).

## Задача

- **Тип задачи:** бинарная классификация (предсказание вероятности ухода клиента).
- **Данные:** 20 000 записей (доля оттока ~20.6%), генерируются локально модулем `src/data/generate.py` с фиксированным `seed` из `params.yaml` для офлайн-воспроизводимости и управляемого дрейфа.
- **Признаки:** 5 числовых (`tenure_months`, `monthly_charges`, `total_charges`, `num_support_calls`, `avg_monthly_gb`), 3 категориальных (`contract_type`, `internet_service`, `payment_method`), 2 бинарных (`has_tech_support`, `is_senior`). Идентификатор `customer_id` исключён.
- **Метрики на валидации (`data/processed/val.csv`) и тесте (`data/processed/test.csv`):** `ROC-AUC`, `PR-AUC`, `F1` (порог задаётся в `params.yaml` -> `evaluate.threshold`, сейчас `0.241`).

## Требования и быстрый старт

### Запуск готового образа одной строкой (GHCR)

```bash
docker run --rm -p 8000:8000 ghcr.io/zancrow20/mlops-islamov:1.0.0
```

Рекомендуемая версия Python: **3.11** (из-за зафиксированных версий `evidently==0.4.40`, `mlflow<3.0`, `prefect<3.0` в `requirements.txt`).

```bash
# 1. Клонировать репозиторий
git clone https://github.com/Zancrow20/mlops-islamov.git
cd mlops-islamov

# 2. Создать и активировать виртуальное окружение (Python 3.11)
python3.11 -m venv .venv
# или через uv: uv venv --python 3.11 --seed .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1

# 3. Установить зависимости и проверить окружение
make install
make check                         # должно вывести environment: OK

# 4. Запустить полный пайплайн
make data                          # сгенерирует data/raw/churn.csv (20 000 строк)
make prepare                       # почистит пропуски и разобьёт на train/val/test (70/10/20)
make train                         # обучит Pipeline, сохранит models/model.joblib и reports/train_metrics.json
```

### Полезные команды

```bash
make test                          # запустить тесты (pytest)
make lint                          # проверить код линтером (ruff)
pre-commit install                 # установить локальные git-хуки
pre-commit run --all-files         # прогнать все pre-commit проверки вручную
make help                          # список всех команд Makefile
make mlflow                        # запустить локальный MLflow UI/Registry (порт 5001)
make serve                         # запустить FastAPI-сервис локально (порт 8000)
```

Для смены модели достаточно изменить `train.model` в `params.yaml` (`logreg`, `random_forest` или `gradient_boosting`) и повторно запустить `make train` — править код не требуется.

## Структура проекта

```text
.
├── Makefile                       # единые команды запуска стадий и проверок
├── params.yaml                    # конфигурация данных, признаков и гиперпараметров моделей
├── pyproject.toml                 # настройки ruff и pytest
├── requirements.txt               # основные зависимости
├── requirements-dev.txt           # dev-зависимости (pytest, ruff, pre-commit)
├── .env.example                   # шаблон переменных окружения (секреты хранятся в .env)
├── .pre-commit-config.yaml        # хуки pre-commit (ruff, check-yaml, лимит 1 МБ, секреты)
├── notebooks/
│   ├── baseline_notebook.py       # исходный «ноутбучный» скрипт
│   └── PROBLEMS.md                # разбор проблем воспроизводимости исходника
├── reports/
│   ├── EXPERIMENTS.md             # сравнение моделей и анализ ROC-AUC vs F1
│   └── train_metrics.json         # метрики последнего обучения на валидации
├── src/
│   ├── config.py                  # загрузка params.yaml и разрешение путей
│   ├── logging_setup.py           # единое логирование
│   ├── smoke_check.py             # проверка окружения (make check)
│   ├── features.py                # ColumnTransformer для numeric / categorical / binary
│   ├── train.py                   # обучение единого Pipeline (препроцессор + модель)
│   └── data/
│       ├── generate.py            # генерация синтетического датасета
│       └── prepare.py             # очистка пропусков и стратифицированный сплит
└── tests/
    └── test_smoke.py              # базовые smoke-тесты
```

## Что уже сделано

### Занятие 1. Окружение и структура проекта

- Разобраны проблемы исходного ноутбука ([`notebooks/PROBLEMS.md`](notebooks/PROBLEMS.md)).
- Признаки и гиперпараметры трёх моделей вынесены в [`params.yaml`](params.yaml).
- Реализована стадия подготовки данных ([`src/data/prepare.py`](src/data/prepare.py)): заполнение пропусков `total_charges` как `monthly_charges * tenure_months` (вместо `dropna`), двухэтапный стратифицированный сплит `70/10/20` с фиксированным `seed`.
- Реализован препроцессор ([`src/features.py`](src/features.py)) на `ColumnTransformer` (`SimpleImputer` + `StandardScaler` для числовых, `SimpleImputer` + `OneHotEncoder(handle_unknown="ignore")` для категориальных, `passthrough` для бинарных).
- Реализовано обучение ([`src/train.py`](src/train.py)) в едином `Pipeline` с сохранением `models/model.joblib` и `reports/train_metrics.json`; проверена полная воспроизводимость (`diff` между прогонами пустой).
- Проведено сравнение 3 моделей ([`reports/EXPERIMENTS.md`](reports/EXPERIMENTS.md)) — лучший результат показала `logreg` (`ROC-AUC = 0.8086`, `PR-AUC = 0.5193`, `F1 = 0.3875`).

### Занятие 2. Git для ML-команды

- Проверена чистота репозитория и настроена работа с секретами через [`.env.example`](.env.example) (`.env` в `.gitignore`).
- Настроен [`.pre-commit-config.yaml`](.pre-commit-config.yaml): `ruff`, `ruff-format`, `check-yaml`, `detect-private-key`, `check-merge-conflict`, `check-added-large-files` (`--maxkb=1000`).
- Настроен процесс разработки через feature-ветки, Pull Requests с ревью и защитой ветки `main`.

### Занятие 3. Конфигурация и детерминизм

- Все магические числа (включая порог `evaluate.threshold`) вынесены в [`params.yaml`](params.yaml), зафиксированы сиды (`np.random.seed`, `random_state`).
- Реализована отдельная проверка на отложенном `test.csv` с quality gate ([`src/evaluate.py`](src/evaluate.py), `make eval`, `reports/eval_metrics.json`, `ROC-AUC = 0.8074 >= 0.75`).
- Добавлен паспорт модели (`models/model_meta.json`), зафиксирован слепок окружения [`requirements.lock.txt`](requirements.lock.txt), проведены 6 экспериментов в [`reports/EXPERIMENTS.md`](reports/EXPERIMENTS.md).

### Занятие 4. Версионирование данных (DVC)

- Инициализирован DVC (`.dvc/`), датасет `data/raw/churn.csv` и модель `models/model.joblib` переведены под версионирование (`*.dvc`).
- Настроен S3-совместимый remote `minio` (`s3://mlops/churn`), секреты вынесены в `.dvc/config.local` (вне Git).
- Проверен откат данных по истории Git (`git checkout HEAD~1 && dvc checkout`) и создан паспорт датасета ([`data/README.md`](data/README.md)).

### Занятие 5. Пайплайны DVC

- Описан воспроизводимый 5-стадийный пайплайн в [`dvc.yaml`](dvc.yaml) (`generate` -> `prepare` -> `validate` -> `train` -> `evaluate`), зафиксирован [`dvc.lock`](dvc.lock).
- Реализована стадия валидации данных ([`src/data/validate.py`](src/data/validate.py), `reports/validation.json`), блокирующая обучение при нарушении порогов.
- Добавлено сохранение ROC-кривой (`reports/roc.json`, `dvc plots show`) и цель `make pipeline` в [`Makefile`](Makefile).
- Проверено воспроизведение с нуля в чистом клоне и проведены 3 эксперимента отдельными коммитами с `dvc metrics diff` ([`reports/EXPERIMENTS.md`](reports/EXPERIMENTS.md)).

### Занятие 6. MLflow Tracking

- Подключён MLflow Tracking в [`src/train.py`](src/train.py) (параметры, числовые метрики, теги `git_sha` и `data_md5`, артефакты `params.yaml`, `roc_curve.png`, `confusion_matrix.png` и модель с сигнатурой) с выключателем `--no-mlflow` для `dvc.yaml`.
- Проведено 12 экспериментов по всем 3 алгоритмам (`logreg`, `gradient_boosting`, `random_forest`, ≥ 3 набора гиперпараметров на каждый), скриншот сравнения — [`reports/mlflow_compare.png`](reports/mlflow_compare.png).
- Подобран оптимальный порог классификации `0.241`, добавлен генератор лидерборда [`scripts/leaderboard.py`](scripts/leaderboard.py) (`make leaderboard` -> [`reports/LEADERBOARD.md`](reports/LEADERBOARD.md)).

## Выбор модели

- **Выбранный алгоритм:** `LogisticRegression` (`logreg`, `C=0.05`, `max_iter=1000`).
  - По итогам 12 прогонов в MLflow линейная модель превзошла `GradientBoostingClassifier` (лучший `ROC-AUC = 0.8059`) и `RandomForestClassifier` (лучший `ROC-AUC = 0.8017`). Вариант `logreg` с `C=0.01` показал чуть более высокий `ROC-AUC` (`0.8093` vs `0.8088`), но уступил по `F1` (`0.5314` vs `0.5404`), поэтому в `params.yaml` оставлен `C=0.05` как лучший баланс ранжирования и качества бинарного решения.
  - Линейная модель также проще, быстрее в инференсе и хорошо соответствует линейной природе логита оттока в данных (`src/data/generate.py`).
- **Основная метрика выбора:** `ROC-AUC` (`0.8088` на валидации, `0.8075` на отложенном тесте, при пороге quality gate `>= 0.75`). Выбрана основной, поскольку устойчива к дисбалансу классов (~20.6% оттока) и оценивает качество ранжирования клиентов по риску независимо от порога. Дополнительно контролируются `PR-AUC` (`0.5203` val / `0.5285` test) и `F1`.
- **Выбранный порог классификации (`evaluate.threshold = 0.241`):**
  - При стандартном пороге `0.5` модель из-за дисбаланса классов редко предсказывала `1`: на валидации `Recall` составлял всего `0.2791` (пропускалось ~72% уходящих клиентов), а `F1` — `0.3808` (`0.4101` на тесте).
  - Снижение порога до `0.241` (найдено по максимуму `F1` на `precision_recall_curve` валидационной выборки) увеличило `Recall` до `0.6893` (ловим ~69% уходящих клиентов) при приемлемом `Precision = 0.4444`, подняв `F1` до `0.5404` на валидации и `0.5356` на тесте без потери `ROC-AUC`. С продуктовой точки зрения удержать склонного к уходу клиента скидкой дешевле, чем потерять его и привлекать нового.

## Данные

1. DVC remote находится в MinIO; адрес S3 хранилища - `http://localhost:9000`; адрес бакета - `s3://mlops/churn`.
2. Чтобы поднять локальный инстанс MinIO в Docker и создать бакет `mlops` нужно:
   - Выполнить команду:

   ```bash
   docker run -d --name minio -p 9000:9000 -p 9001:9001 \
     -e MINIO_ROOT_USER=change_user -e MINIO_ROOT_PASSWORD=change_password \
     cgr.dev/chainguard/minio server /data --console-address ":9001"
   ```

   - `http://localhost:9001` - адрес веб-консоли; здесь надо будет авторизоваться и после этого создать бакет `mlops`: Слева Buckets -> Create Bucket -> имя: `mlops` -> Create Bucket.

3. Чтобы настроить ключи доступа для DVC к MinIO локально нужно выполнить 2 команды:
   - `dvc remote modify --local minio access_key_id change_user` - выставляет логин пользователя в локальном конфиге `.dvc/config.local` (не идет в репо, находится в `.gitignore`).
   - `dvc remote modify --local minio secret_access_key change_password` - выставляет пароль пользователя в локальном конфиге `.dvc/config.local` (не идет в репо, находится в `.gitignore`).
4. Работа с DVC:
   - Чтобы получить датасет и модель необходимо выполнить команду `dvc pull`, которая подтянет актуальные для текущего коммита данные.
   - Для обновления датасета и модели необходимо использовать команды `dvc add` и `dvc push`.
5. Паспорт датасета находится в [data/README.md](data/README.md).

### Ответы на вопросы:

1. "Почему .dvc-файл нужно коммитить, а сам датасет — нет?" - `.dvc` - небольшие текстовые указатели на конкретную версию данных, которые связаны с конкретным коммитом кода.
2. "Что сломается, если сделать наоборот?" - если сделать наоборот, то:
   - История Git будет постоянно раздуваться с каждым изменением датасета и модели, например, если модель весит 10 МБ, то каждое ее изменение будет добавлять в размер репозитория по 10 МБ. `git clone` будет клонировать репозиторий каждый раз всё медленнее и медленнее.
   - Сломается DVC у всей команды — без .dvc-файлов в репозитории `dvc pull` и `dvc checkout` на другой машине не будут знать, какие версии данных и моделей скачивать из remote; при этом `dvc add` конфликтует с файлами, уже отслеживаемыми Git.
3. "Что произойдёт, если убрать `src/features.py` из deps стадии `train`?" - если изменить логику препроцессинга в `src/features.py`, то DVC при `dvc repro` сравнит только перечисленные зависимости (`deps`), решит что стадия `train` не изменилась (didn't change, skipping), и оставит в `models/model.joblib` и `reports/train_metrics.json` старую модель и старые метрики.
4. "Почему это опаснее, чем ошибка, которая роняет скрипт?" - падение скрипта видно сразу, а пропущенная зависимость не выбрасывает ошибку, получается тихий отказ, при этом все пайплайны зеленые, но происходит рассинхронизация кода и обученной модели. Такого рода ошибки могут незаметно проскользнуть в продовую среду.
5. "Зачем логировать `data_md5` в MLflow, если `git_sha` уже логируется?" - `git_sha` фиксирует только последний коммит кода (и состояние `dvc.lock` на момент того коммита), но не гарантирует, какие именно данные лежали на диске во время прогона: данные могли перегенерировать или обновить локально без нового коммита (`dirty working tree`). Кроме того, тег `data_md5` прямо в MLflow UI позволяет сразу видеть и фильтровать прогоны по конкретной версии датасета без ручного поиска по истории Git и `dvc.lock`.
6. "Почему проверка `pytest` в CI полезнее, чем та же проверка в `pre-commit`, хотя команда одна и та же?"
   - **Чистое окружение:** `pre-commit` запускает тесты на локальной машине, где могут лежать незакоммиченные файлы, старые данные или вручную установленные пакеты. CI каждый раз стартует на чистой виртуалке (`ubuntu-latest`) строго по `requirements*.txt` и ловит ошибки «у меня локально работало».
   - **Невозможно обойти:** `pre-commit` можно забыть установить или обойти флагом `git commit --no-verify`. CI с `Require status checks` на `main` запускается на сервере автоматически и физически блокирует мерж красного кода.
   - **Проверка слияния с `main`:** `pre-commit` проверяет только локальный коммит, а CI проверяет PR в актуальном состоянии поверх `main`, отлавливая конфликты логики между разными ветками.
   - **Прозрачность и скорость работы:** вывод `pre-commit` видит только автор, а в CI логи, артефакты и метрики видны ревьюеру прямо в PR. При этом локальные коммиты остаются быстрыми (только линтер/формат/секреты), а тяжёлые тесты и пайплайн идут в фоне на раннерах GitHub.
7. "У вас в проде образ `v1.2.0` и модель `v7`. Модель деградировала. Что вы откатываете и почему?"
   - **Откатываем только модель в MLflow Model Registry (переводим алиас `@champion` с `v7` на `v6` и вызываем `POST /reload` у сервиса), а образ `v1.2.0` оставляем без изменений.**
   - **Почему:** версия сервиса (`v1.2.0`) отвечает за код и HTTP-контракт API, а версия модели (`v7`) — за качество предсказаний; это две независимые оси. Код сервиса `v1.2.0` исправен, поэтому пересборка или откат Docker-образа не нужны — переключение алиаса и `/reload` занимают секунды вместо минут и не затрагивают новые фичи API из `v1.2.0`. _(Откатывать сам Docker-образ имело бы смысл только если модель была жёстко зашита в образ без Registry, либо если деградация вызвана багом в коде препроцессинга/API внутри `v1.2.0`.)_

## Тестирование и покрытие

Набор из **24 тестов** (`tests/test_smoke.py`, `tests/test_data.py`, `tests/test_features.py`, `tests/test_model.py`) проверяет схему и чистоту данных, детерминированность сплита, устойчивость препроцессора, поведенческие и метаморфные свойства модели, отсутствие дублей и утечки таргета, работу на одной строке и скорость батчевого инференса.

```bash
make test                                              # полный прогон (24 теста, ~0.2 с)
pytest -m "not slow"                                   # быстрый прогон без медленных тестов
pytest --cov=src --cov-report=term-missing             # прогон с отчётом покрытия
```

**Текущее покрытие `src/`:** **28%** (122 из 443 строк; ключевые модули: `src/features.py` — 100%, `src/config.py` — 88%, `src/data/generate.py` — 68%, `src/data/prepare.py` — 62%).

**Какие части кода бессмысленно покрывать unit-тестами ради 100% и почему:**

- **CLI-точки входа `main()` и `if __name__ == "__main__"`** (`generate.py`, `prepare.py`, `train.py`, `evaluate.py`, `validate.py`) — это «склеивающий» код (`argparse`, `read_csv`/`to_csv`, `joblib.dump`, `json.dump`, логирование). Чтобы покрыть его unit-тестами, пришлось бы мокать файловую систему и CLI; такие тесты хрупкие, не ловят ML-баги и дублируют сквозную проверку `dvc repro`.
- **Диагностический скрипт `src/smoke_check.py`** — печатает версии установленных пакетов окружения (`make check`); unit-тест на вывод версий не даёт практической защиты.
- **Интеграционный код с внешними сервисами и графикой** (`log_to_mlflow()` в `src/train.py`, загрузка из живого MLflow Model Registry в `src/service/model_loader.py`) — мокать весь `MlflowClient` и `matplotlib` ради процента бессмысленно: тест проверит сами моки, а не реальный контракт. Эти части проверяются интеграционными тестами на поднятом стенде (`@pytest.mark.integration`), а поведение сервиса — API-тестами.
- **Главный вывод:** в ML-системах процент строкового покрытия не равен качеству защиты — важнее, чтобы тесты ловили «тихие» поломки (например, сдвиг таргета или утечку признаков), а не проверяли каждую строчку `print`/`argparse`.

## CI и кэширование (GitHub Actions)

Workflow [`.github/workflows/ci.yml`](.github/workflows/ci.yml) запускается на каждый Pull Request и push в `main` двумя параллельными job:

- **`quality`** — `ruff check`, `ruff format --check` (`src tests scripts`) и `pytest --cov=src`;
- **`pipeline`** — воспроизведение на 4000 строках (`generate` -> `prepare` -> `train --no-mlflow` -> `evaluate` с quality gate), публикация артефакта `reports/` и комментария с таблицей метрик в PR.

**Кэширование окружения (`.venv` через `actions/cache@v4`):** ключ кэша включает ОС, точную версию Python и хеш `requirements*.txt` — при cache hit шаг установки зависимостей пропускается полностью.

| Job                | 1-й прогон (холодный кэш, cache miss) | 2-й прогон (тёплый кэш, cache hit) | Ускорение |
| ------------------ | ------------------------------------: | ---------------------------------: | --------: |
| `quality`          |                         1m 27s (87 с) |                                16s |  **5.4×** |
| `pipeline`         |                         1m 23s (83 с) |                                29s |  **2.9×** |
| **Total duration** |                     **1m 30s (90 с)** |                            **37s** |  **2.4×** |

**Проверка блокировки мержа:** в тестовом PR #18 [test/break-behavioral-test](https://github.com/Zancrow20/mlops-islamov/pull/18) (закрыт без мержа) был намеренно инвертирован знак `support_calls` в `src/data/generate.py`. Несмотря на зелёный `pipeline` (`ROC-AUC = 0.8279`), поведенческий тест уронил обязательный чек `CI / quality`, заблокировав мерж — скриншот в [`reports/ci_blocked_pr.png`](reports/ci_blocked_pr.png).

## HTTP API (контракт сервиса)

Инференс-сервис поднимается локально командой `make serve` (базовый URL: `http://localhost:8000`, интерактивная документация: `/docs`, `/redoc`, схема OpenAPI: `/openapi.json`).

Каждый ответ содержит заголовок `X-Request-ID`. Если клиент передаёт свой `X-Request-ID` в запросе, сервис пробрасывает его в ответ и во все строки логов для сквозной трассировки; иначе генерируется UUID v4.

### Эндпоинты

| Метод и путь          | Назначение                                                            | Тело запроса                 | Успешный ответ (`200 OK`)                                   |
| --------------------- | --------------------------------------------------------------------- | ---------------------------- | ----------------------------------------------------------- |
| `GET /health`         | Проверка готовности процесса и модели                                 | —                            | `status` (`ok`/`degraded`), `model_loaded`, `model_version` |
| `POST /predict`       | Прогноз оттока для одного клиента                                     | `Customer`                   | `churn_probability`, `churn`, `threshold`, `model_version`  |
| `POST /predict/batch` | Батчевый прогноз (от 1 до 1000 клиентов)                              | `{"items": [Customer, ...]}` | `predictions: [Prediction, ...]`, `count`                   |
| `POST /explain`       | Прогноз + топ-5 факторов, повлиявших на решение                       | `Customer`                   | `Prediction` + `method`, `top_features`                     |
| `POST /reload`        | Перезагрузка модели из MLflow Registry / диска без рестарта           | —                            | `status`, `previous_version`, `model_version`               |
| `GET /model/info`     | Возвращает номер версии, дату регистрации и git_sha текущего чемпиона | -                            | `ModelInfoResponse`                                         |

### Формат объекта `Customer`

| Поле                | Тип             | Обязательно | Допустимые значения / диапазон                                             | Описание                                           |
| ------------------- | --------------- | :---------: | -------------------------------------------------------------------------- | -------------------------------------------------- |
| `tenure_months`     | `int`           |     да      | `0..200`                                                                   | Стаж клиента в месяцах                             |
| `monthly_charges`   | `float`         |     да      | `0..1000`                                                                  | Ежемесячный платёж                                 |
| `total_charges`     | `float \| null` |     нет     | `>= 0`                                                                     | Суммарные начисления (`null` заполняется медианой) |
| `contract_type`     | `string`        |     да      | `"month-to-month"`, `"one_year"`, `"two_year"`                             | Тип контракта                                      |
| `internet_service`  | `string`        |     да      | `"fiber"`, `"dsl"`, `"none"`                                               | Тип интернета                                      |
| `payment_method`    | `string`        |     да      | `"electronic_check"`, `"mailed_check"`, `"bank_transfer"`, `"credit_card"` | Способ оплаты                                      |
| `num_support_calls` | `int`           |     да      | `0..100`                                                                   | Число обращений в поддержку                        |
| `has_tech_support`  | `int`           |     да      | `0` или `1`                                                                | Подключена ли техподдержка                         |
| `is_senior`         | `int`           |     да      | `0` или `1`                                                                | Пожилой клиент                                     |
| `avg_monthly_gb`    | `float`         |     да      | `0..5000`                                                                  | Средний трафик, ГБ/мес                             |

### Примеры запросов и ответов

**`POST /predict`** (пример тела лежит в [`examples/request.json`](examples/request.json)):

```json
{
  "churn_probability": 0.925187,
  "churn": 1,
  "threshold": 0.241,
  "model_version": "registry:churn-classifier@champion (v3)"
}
```

**`POST /explain`** (поле `method` равно `"linear_contribution"` для локальных вкладов линейной модели или `"global_importance"` для глобальной важности деревьев):

```json
{
  "churn_probability": 0.925187,
  "churn": 1,
  "threshold": 0.241,
  "model_version": "registry:churn-classifier@champion (v3)",
  "method": "linear_contribution",
  "top_features": [
    { "feature": "num__tenure_months", "contribution": 1.207725 },
    { "feature": "num__num_support_calls", "contribution": 0.914723 },
    { "feature": "num__monthly_charges", "contribution": 0.884607 },
    {
      "feature": "cat__contract_type_month-to-month",
      "contribution": 0.771167
    },
    {
      "feature": "cat__payment_method_electronic_check",
      "contribution": 0.244573
    }
  ]
}
```

### Коды ответов

| Код   | Значение                                                                                                                       | Что делать потребителю                                              |
| ----- | ------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------- |
| `200` | Успешная обработка запроса                                                                                                     | Использовать тело ответа                                            |
| `422` | Ошибка валидации входного JSON (пропущено поле, значение вне диапазона, неизвестная категория, пустой батч или > 1000 записей) | Исправить запрос по массиву `detail` — повтор без правок бессмыслен |
| `500` | Внутренняя ошибка сервиса (в т.ч. неудачная перезагрузка в `POST /reload`; при этом прежняя модель остаётся в памяти)          | Проверить логи по `X-Request-ID`                                    |
| `503` | Модель не загружена (`GET /health` возвращает `status: "degraded"`)                                                            | Повторить позже или переключить трафик на другую реплику            |

### Производительность: 100 одиночных запросов против 1 батча на 100 записей

| Режим                                           | Суммарное время | Время на 1 клиента | Ускорение |
| ----------------------------------------------- | --------------: | -----------------: | --------: |
| 100 × `POST /predict` (последовательно, `curl`) |       `0.841 s` |         `~8.41 ms` |      `1×` |
| 1 × `POST /predict/batch` (100 записей)         |      `0.0049 s` |        `~0.049 ms` | **~172×** |

**Почему батч быстрее на два порядка:**

1. **Сетевой и HTTP-оверхед:** в 100 одиночных вызовах 100 раз стартует `curl`, 100 раз открывается TCP-соединение, парсится JSON, выполняется middleware и пишется лог; в батче всё это делается 1 раз.
2. **Накладные расходы Python/pandas:** одиночный `/predict` 100 раз читает `params.yaml`, создаёт 100 мини-`DataFrame` и 100 раз вызывает `ColumnTransformer.transform()`.
3. **Векторизация (SIMD / BLAS):** на батче `(100, d)` матричное умножение `X @ w` выполняется одним вызовом нативной C/BLAS-библиотеки с использованием векторных инструкций CPU, без Python-цикла по строкам.

## Контейнеризация (Docker)

Сервис упакован в multi-stage образ [`docker/Dockerfile`](docker/Dockerfile) на базе `python:3.11-slim` с отдельным списком рантайм-зависимостей [`docker/requirements-service.txt`](docker/requirements-service.txt) (без `mlflow`, `dvc`, `prefect`, `evidently`), непривилегированным пользователем `appuser` (`uid 10001`), встроенным `HEALTHCHECK` и [`.dockerignore`](.dockerignore) (контекст сборки `< 1 МБ`).

```bash
make docker-build                  # собрать образ churn-service:local (162 MB content size)
make docker-run                    # запустить контейнер с монтированием models/ (read-only)
```

### Оптимизация размера образа

Пошаговые замеры на `docker images` (сравнение от наивного образа до финального `churn-service:local`):

| Этап оптимизации                                                                   | Контекст сборки | `CONTENT SIZE` | `DISK USAGE` | Изменение `CONTENT SIZE` |
| ---------------------------------------------------------------------------------- | --------------: | -------------: | -----------: | -----------------------: |
| 1. Исходный (`python:3.11`, без `.dockerignore`, single-stage, `requirements.txt`) |       `1.06 GB` |      `1.38 GB` |    `5.49 GB` |                  базовый |
| 2. + `.dockerignore`                                                               |       `2.65 kB` |      `1.07 GB` |    `4.00 GB` |       `−310 MB` (`−22%`) |
| 3. + `python:3.11-slim` + `--no-cache-dir`                                         |       `2.01 kB` |       `517 MB` |    `2.40 GB` |       `−553 MB` (`−52%`) |
| 4. + multi-stage (`builder` -> `runtime`, без `build-essential`)                   |       `2.01 kB` |       `413 MB` |    `1.98 GB` |       `−104 MB` (`−20%`) |
| 5. + отдельные `docker/requirements-service.txt` (`churn-service:local`)           |        `< 1 MB` |   **`162 MB`** | **`768 MB`** |   **`−251 MB` (`−61%`)** |

Итого: размер образа снижен с **`1.38 GB` до `162 MB` (в 8.5×)**, место на диске — с `5.49 GB` до `768 MB` (в 7.1×), контекст сборки — с `1.06 GB` до `2.65 kB`.

### Анализ слоёв (`docker history churn-service:local`) и проверка non-root

- **Самый тяжёлый слой:** `COPY --from=builder /install /usr/local` — **`438 MB`** (~72% от суммы слоёв). В нём лежат рантайм-библиотеки научного стека (`scipy`, `scikit-learn`, `pandas`, `numpy`) вместе с их нативными C/C++/Fortran-расширениями и OpenBLAS.
- **Остальные заметные слои:** базовый `debian:trixie` (`110 MB`) и интерпретатор `Python 3.11` (`52.1 MB`). Наш собственный код (`src/` — `213 kB`), конфиг (`params.yaml` — `12.3 kB`) и модель (`models/` — `24.6 kB`) занимают всего **`~250 kB` (0.04%)**. Дальнейшее существенное сжатие возможно только при отказе от `pandas`/`scikit-learn` в рантайме (например, экспорт модели в ONNX + `onnxruntime`).
- **Проверка непривилегированного пользователя:** `docker run --rm churn-service:local whoami` -> `appuser` (не `root`).

### Фиксация базового образа по digest (размен)

Базовый образ в [`docker/Dockerfile`](docker/Dockerfile) зафиксирован по криптографическому digest (`python:3.11-slim@sha256:460ebf263e489b10d56154d7e3f4380623a3dbbb28c1c71d49a0a9766864801d`).

- **Плюс (воспроизводимость):** тег `python:3.11-slim` мутабелен и регулярно перевешивается на новые сборки Debian/Python; фиксация по `sha256` гарантирует, что сборка сегодня и через месяц использует побайтово один и тот же базовый образ.
- **Минус (своевременность обновлений безопасности):** патчи безопасности базового образа перестают приезжать автоматически. Digest необходимо периодически обновлять осознанно (в продакшене это автоматизируют через Dependabot / Renovate с прогоном CI).

### Отчёт сканера уязвимостей (`docker scout cves`)

Проверка: `docker scout cves churn-service:local --only-severity critical,high` (проиндексировано 179 пакетов). Найдено **5 уязвимостей в 3 пакетах** (`2 CRITICAL`, `3 HIGH`), все пришли из базового образа `python:3.11-slim` (Debian 13 trixie), в зависимостях инференса (`fastapi`, `scikit-learn`, `pandas`, `numpy` и др.) критических и высоких CVE не обнаружено:

| Пакет (источник)                              | CVE и уровень                                                                        | Фикс        | Анализ и решение                                                                                                                                                                                                                                                                                                 |
| --------------------------------------------- | ------------------------------------------------------------------------------------ | ----------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `perl 5.40.1-6+deb13u1` (Debian base)         | `CVE-2026-151128` (CRITICAL), `CVE-2026-151129` (CRITICAL), `CVE-2026-148636` (HIGH) | `not fixed` | **Неприменимо (not applicable):** `perl` не используется сервисом инференса, попал транзитивно из базового `debian:trixie`. Фикса в Debian пока нет; отслеживаем обновление базового digest (или переход на distroless/Chainguard).                                                                              |
| `wheel 0.45.1` (базовый Python image)         | `CVE-2026-24049` (HIGH, Path Traversal)                                              | `0.46.2`    | **Неприменимо в рантайме:** уязвимость относится к распаковке `.whl`-архивов при установке пакетов; в `runtime`-контейнере пакеты не устанавливаются, пользовательский ввод проходит только через Pydantic и `scikit-learn`. Закрывается обновлением `wheel>=0.46.2` или удалением сборочных утилит в `runtime`. |
| `jaraco-context 5.3.0` (базовый Python image) | `CVE-2026-23949` (HIGH)                                                              | `6.1.0`     | **Неприменимо в рантайме:** сборочная зависимость `setuptools` из базового образа, не импортируется и не вызывается в коде инференса. Закрывается обновлением `jaraco.context>=6.1.0` или обновлением базового digest.                                                                                           |

## Локальный прод-стенд (`docker-compose`)

Полный стек описан в [`docker/docker-compose.yml`](docker/docker-compose.yml) (`name: churn-mlops`). Секреты (пароли PostgreSQL и MinIO) вынесены в локальный `.env` (в `.gitignore`), шаблон — [`.env.example`](.env.example).

```bash
cp .env.example .env               # задать локальные пароли (без URL-символов : @ / ? # %)
make up                            # собрать и поднять весь стенд (с нуля ~12 с)
make down                          # остановить контейнеры (тома pgdata/miniodata сохраняются)
```

### Схема стенда

```mermaid
flowchart LR
    Host["Хост (браузер / curl / src.train)"]

    subgraph Net["Внутренняя сеть Docker Compose (churn-mlops_default)"]
        API["api — FastAPI (churn-service:local)<br/>порт 8000 · лимит 512M"]
        MLflow["mlflow — Tracking & Registry<br/>порт 5000 (--serve-artifacts) · лимит 768M"]
        PG["postgres — PostgreSQL 16 Alpine<br/>порт 5432 · лимит 256M"]
        MinIO["minio — S3 (Chainguard MinIO)<br/>порты 9000 / 9001 · лимит 256M"]
        Init["minio-init (one-shot, Exited 0)<br/>создаёт бакет mlflow · лимит 128M"]
    end

    ModelsVol[("Bind mount (ro)<br/>../models:/app/models")]
    PGVol[("Volume<br/>pgdata")]
    MinIOVol[("Volume<br/>miniodata")]

    Host -->|"localhost:8000"| API
    Host -->|"localhost:5001 -> 5000"| MLflow
    Host -->|"localhost:9000 / 9001"| MinIO

    API -->|"HTTP http://mlflow:5000 (@champion)"| MLflow
    API -.->|"фолбэк при недоступности MLflow"| ModelsVol
    MLflow -->|"SQL postgres:5432"| PG
    MLflow -->|"S3 http://minio:9000 (s3://mlflow/)"| MinIO
    Init -->|"mc mb local/mlflow"| MinIO

    PG --- PGVol
    MinIO --- MinIOVol
```

_Порт MLflow проброшен наружу как `5001:5000` (на macOS порт `5000` занят AirPlay Receiver); внутри compose-сети сервисы общаются исключительно по именам (`mlflow:5000`, `postgres:5432`, `minio:9000`)._

### Проверка отказоустойчивости (фолбэк при падении MLflow)

1. В поднятом стенде обучили модель `MLFLOW_TRACKING_URI=http://localhost:5001 python -m src.train`, назначили v1 алиас `@champion` и перевели `api` на Registry через `POST /reload` -> `registry:churn-classifier@champion (v1)`.
2. Остановили контейнер MLflow: `docker compose --env-file .env -f docker/docker-compose.yml stop mlflow`.
3. **Уже работающий `api`:** `POST /predict` продолжил отвечать `200 OK` (`churn_probability: 0.925187`, `29.6 мс`) из модели в памяти.
4. **Перезагрузка без MLflow (`POST /reload`):** за **`419.2 мс`** в логах зафиксирован `WARNING` о недоступности `http://mlflow:5000` с ошибкой `NameResolutionError` с тем же `X-Request-ID`, после чего сервис автоматически переключился на локальный файл (`registry:churn-classifier@champion (v1)` -> `local:logreg@7dddbc0` из read-only тома `../models`).
5. Повторный `POST /predict` вернул идентичный прогноз `0.925187` за **`11.3 мс`** — отказ вспомогательного сервиса Registry не прерывает работу инференса.

## Релизы

Публикация Docker-образов автоматизирована в [`.github/workflows/cd.yml`](.github/workflows/cd.yml) и запускается по пушу аннотированного SemVer-тега `v*`:

```bash
git tag -a v1.1.0 -m "Описание релиза"
git push origin v1.1.0
```

Workflow обучает модель, собирает образ локально, прогоняет гейт размера (`< 500 МБ`), проверяет живой контейнер (`/health` и `/predict`), генерирует SBOM (`sbom.spdx.json`) и только после этого публикует в GHCR теги `X.Y.Z`, `X.Y` и `sha-...`.

### Правила SemVer (`MAJOR.MINOR.PATCH`) в этом проекте

- **MAJOR (`2.0.0`):** ломающее изменение HTTP-контракта (удаление/переименование поля в `Customer` или `Prediction`, изменение URL эндпоинта, несовместимое изменение кодов ответа).
- **MINOR (`1.1.0`):** обратно совместимое добавление функциональности (новый эндпоинт вроде `GET /model/info`, новое опциональное поле в ответе, новый режим работы).
- **PATCH (`1.0.1`):** обратно совместимое исправление бага, обновление базового digest / безопасности или правка зависимостей без изменения контракта API.
- _Обновление весов модели без изменения кода сервиса не требует нового релиза образа — достаточно промоута новой версии в MLflow Registry (`@champion`) и вызова `POST /reload`._

### Откат на предыдущий образ

Все релизные образы в GHCR неизменяемы и привязаны к тегу версии (`1.0.0`, `1.1.0`) и хешу коммита (`sha-...`). Для отката сервиса достаточно переключить деплой на предыдущий тег:

```bash
docker pull ghcr.io/zancrow20/mlops-islamov:1.0.0
docker run --rm -p 8000:8000 ghcr.io/zancrow20/mlops-islamov:1.0.0
```

## Правила проекта

1. **Никаких абсолютных путей** — только `src.config.resolve()`.
2. **Никаких магических чисел в коде** — все параметры в `params.yaml`.
3. **Данные и модели не коммитятся в Git** (в `.gitignore`, версионируются через DVC).
4. **Секреты — только через переменные окружения** (`.env` в `.gitignore`, шаблон в `.env.example`).
5. **Изменения в `main` — только через ветки и Pull Request.**
