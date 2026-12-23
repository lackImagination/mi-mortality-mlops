# Прогноз летального исхода при инфаркте миокарда

Учебный MLOps-проект. Используются DVC, MLflow, FastAPI, Docker, Prometheus и Grafana.

Модель не предназначена для клинического применения. Журналы содержат медицинские признаки, поэтому при реальном использовании потребуются ограничение доступа и защищённое хранилище.

## Состав проекта

- Загрузка датасета UCI с проверкой SHA-256.
- Очистка и стратифицированное разбиение из ДЗ 1.
- Модель `HistGradientBoostingClassifier` с фиксированными параметрами.
- DVC-стадии `download`, `prepare`, `train`.
- Логирование обучения и сравнения моделей в MLflow.
- API с методами `/predict`, `/feedback`, `/health`, `/monitoring`, `/metrics`.
- Журналы прогнозов и фактических исходов в JSONL.
- Метрики задержки, ошибок, дрейфа и качества в Prometheus и Grafana.
- Проверка условий переобучения, контроль кандидата и резервное копирование.

Подробное описание находится в `REPORT.md`.

## Установка и воспроизведение

Нужны Python 3.12 или 3.13.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
dvc repro
dvc metrics show
```

Команда `dvc repro` скачивает данные, создаёт обучающую и тестовую выборки, обучает модель и сохраняет метрики. Полученные файлы появляются в `data`, `models` и `metrics`.

Данные, модели, логи и каталог `mlruns` не хранятся в Git. В репозитории остаются код, настройки, контрольные суммы DVC и небольшие отчёты с метриками.

Локальное DVC-хранилище находится в `storage/dvc`.

```bash
dvc status
dvc dag
dvc push
```

## MLflow

По умолчанию результаты записываются в `./mlruns`.

```bash
mlflow ui --host 0.0.0.0 --port 5002
```

Сравнение трёх моделей на одинаковых фолдах.

```bash
python -m src.experiment
```

Сокращённый запуск.

```bash
python -m src.experiment --models logistic_regression,hist_gradient_boosting --cv-folds 3
```

Для записи в MLflow из Docker Compose используется другой адрес.

```bash
MLFLOW_TRACKING_URI=http://localhost:5001 python -m src.train
```

## Запуск API без Docker

```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000
python scripts/smoke_test.py
```

Документация API доступна на http://localhost:8000/docs.

В `/predict` можно передать полный или частичный набор признаков. Пропуски обрабатываются правилами, обученными на тренировочной выборке. Неизвестные признаки отклоняются с кодом 422.

```bash
curl -X POST http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"features":{"AGE":65,"SEX":1,"S_AD_ORIT":140,"D_AD_ORIT":90,"TIME_B_S":2}}'
```

Ответ содержит вероятность, класс, порог, версию модели и `request_id`. Фактический исход передаётся после его получения.

```bash
curl -X POST http://localhost:8000/feedback \
  -H 'Content-Type: application/json' \
  -d '{"request_id":"<request_id>","actual_target":0}'
```

## Docker Compose

Сначала нужно выполнить `dvc repro`.

```bash
docker compose up --build -d
```

| Сервис | Адрес |
|---|---|
| API | http://localhost:8000 |
| MLflow | http://localhost:5001 |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 |

Для Grafana используются логин `admin` и пароль `admin`. Дашборд `MI model — MLOps monitoring` загружается из `monitoring/grafana`.

Остановка сервисов.

```bash
docker compose down
```

## Проверка мониторинга

Обычные запросы с передачей известных исходов.

```bash
python scripts/simulate_traffic.py --requests 100 --feedback
```

Симуляция сдвига возраста и артериального давления.

```bash
python scripts/simulate_traffic.py --requests 100 --drift --feedback
python -m src.drift
curl http://localhost:8000/monitoring
```

PSI вычисляется по последним 500 прогнозам после накопления 30 наблюдений. Значение ниже 0.10 означает стабильное распределение, от 0.10 до 0.20 требует внимания, от 0.20 считается дрейфом признака.

Дрейф без снижения качества не запускает замену модели.

## Переобучение

Проверка условий без обучения.

```bash
python -m src.retrain
```

Обучение при сработавшем условии.

```bash
python -m src.retrain --execute
```

Ручной запуск.

```bash
python -m src.retrain --execute --force
```

Новая модель сначала сохраняется в `models/candidate`. Действующая модель заменяется только после проверки PR-AUC, ROC-AUC и recall. Прежняя версия сохраняется в `models/rollback/<timestamp>`. После замены нужно перезапустить API.

## Тесты

```bash
pytest
```

Тесты проверяют расчёт PSI, правила переобучения, замену модели, прогнозы, обратную связь и обработку ошибок входных данных.

## Данные

UCI Myocardial Infarction Complications. DOI `10.24432/C53P5M`, лицензия CC BY 4.0. Контрольная сумма исходного файла записана в `params.yaml`.
