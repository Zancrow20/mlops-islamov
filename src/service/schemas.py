"""Pydantic-схемы (DTO) для HTTP-контракта инференс-сервиса.

Схема — граница системы: всё, что не прошло валидацию (опечатка в категории,
отрицательный стаж, пустой или слишком большой батч), получает 422 и не доходит до модели.
"""

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

ContractType = Literal["month-to-month", "one_year", "two_year"]
InternetService = Literal["fiber", "dsl", "none"]
PaymentMethod = Literal["electronic_check", "mailed_check", "bank_transfer", "credit_card"]


class Customer(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "tenure_months": 3,
                    "monthly_charges": 89.4,
                    "total_charges": 268.2,
                    "contract_type": "month-to-month",
                    "internet_service": "fiber",
                    "payment_method": "electronic_check",
                    "num_support_calls": 4,
                    "has_tech_support": 0,
                    "is_senior": 0,
                    "avg_monthly_gb": 61.3,
                }
            ]
        }
    )

    tenure_months: int = Field(..., ge=0, le=200, description="Стаж клиента в месяцах")
    monthly_charges: float = Field(..., ge=0, le=1000, description="Ежемесячный платёж")
    total_charges: Optional[float] = Field(None, ge=0, description="Суммарные начисления")
    contract_type: ContractType
    internet_service: InternetService
    payment_method: PaymentMethod
    num_support_calls: int = Field(..., ge=0, le=100, description="Число обращений в поддержку")
    has_tech_support: int = Field(..., ge=0, le=1, description="Подключена ли техподдержка (0/1)")
    is_senior: int = Field(..., ge=0, le=1, description="Пожилой клиент (0/1)")
    avg_monthly_gb: float = Field(..., ge=0, le=5000, description="Средний трафик, ГБ/мес")


class BatchRequest(BaseModel):
    # Верхняя граница обязательна: запрос на миллион строк положит сервис по OOM.
    items: list[Customer] = Field(..., min_length=1, max_length=1000)


class Prediction(BaseModel):
    churn_probability: float
    churn: int
    threshold: float
    model_version: str


class BatchPrediction(BaseModel):
    predictions: list[Prediction]
    count: int


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str


class FeatureContribution(BaseModel):
    feature: str
    contribution: float


class Explanation(BaseModel):
    churn_probability: float
    churn: int
    threshold: float
    model_version: str
    method: Literal["linear_contribution", "global_importance"]
    top_features: list[FeatureContribution]


class ReloadResponse(BaseModel):
    status: str
    previous_version: str
    model_version: str


class ModelInfoResponse(BaseModel):
    source: str
    version: str
    git_sha: str
    registered_at: Optional[str] = None
    name: Optional[str] = None
    alias: Optional[str] = None
    run_id: Optional[str] = None
