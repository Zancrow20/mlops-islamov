# Таблица лидеров MLflow (Топ-5 по ROC-AUC)

Эксперимент: `churn`

| Чемпион | Модель | Ключевые параметры | ROC-AUC | PR-AUC | F1 | `git_sha` | Дата (UTC) |
|---|---|---|---:|---:|---:|---|---|
| 🏆 | `logreg` | `C=0.05, max_iter=1000` | 0.8088 | 0.5203 | 0.5404 | `5c6f524` | 2026-12-10 16:08 |
|  | `logreg` | `C=0.05, max_iter=1000` | 0.8088 | 0.5203 | 0.3808 | `5c6f524` | 2026-12-10 15:27 |
|  | `logreg` | `C=1.0, max_iter=1000` | 0.8086 | 0.5193 | 0.3875 | `5c6f524` | 2026-12-10 15:27 |
|  | `gradient_boosting` | `learning_rate=0.05, max_depth=3, max_features=0.8, min_samples_leaf=10, n_estimators=200, subsample=0.8` | 0.8052 | 0.5040 | 0.3705 | `5c6f524` | 2026-12-10 15:35 |
|  | `gradient_boosting` | `learning_rate=0.1, max_depth=3, max_features=0.8, min_samples_leaf=10, n_estimators=200, subsample=0.8` | 0.8006 | 0.4985 | 0.3981 | `5c6f524` | 2026-12-10 15:31 |
