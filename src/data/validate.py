# Скрипт читает data/processed/train.csv и завершается кодом 1,
# если нарушено хоть одно правило:

from __future__ import annotations

import json
import sys

import pandas as pd

from src.config import TARGET, load_params, resolve
from src.logging_setup import setup_logging

log = setup_logging()

CHECKS = {
    "строк не меньше минимума": lambda df, p: len(df) >= p["min_rows"],
    "доля пропусков в норме": lambda df, p: df.isna().mean().max() <= p["max_missing_share"],
    "доля оттока осмысленна": lambda df, p: p["target_rate"][0] < df[TARGET].mean() < p["target_rate"][1],
    "нет дублей по клиенту": lambda df, p: not df["customer_id"].duplicated().any(),
    "стаж в допустимом диапазоне": lambda df, p: df["tenure_months"].between(0, 200).all(),
}


def main() -> None:
    params = load_params()
    val_cfg = params["validate"]
    train_path = resolve(params["data"]["processed_dir"]) / "train.csv"
    df = pd.read_csv(train_path)

    passed: list[str] = []
    failed: list[str] = []

    for name, check in CHECKS.items():
        ok = bool(check(df, val_cfg))
        if ok:
            passed.append(name)
            log.info("OK   | %s", name)
        else:
            failed.append(name)
            log.error("FAIL | %s", name)

    report = {
        "ok": len(failed) == 0,
        "passed": passed,
        "failed": failed,
    }

    report_path = resolve("reports/validation.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, mode="w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
        file.write("\n")

    if failed:
        log.error("Валидация данных не пройдена (%d ошибок)", len(failed))
        sys.exit(1)

    log.info("Валидация данных пройдена: %d/%d проверок", len(passed), len(CHECKS))


if __name__ == "__main__":
    main()
