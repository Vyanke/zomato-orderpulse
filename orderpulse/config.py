"""Application settings loaded via Pydantic v2."""
from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    project_name: str = "Zomato OrderPulse"
    environment: str = "development"
    seed: int = 42
    raw_orders_path: Path = Path("data/raw/orders_base.csv")
    policies_dir: Path = Path("data/policies")
    processed_dir: Path = Path("data/processed")
    models_dir: Path = Path("artifacts/models")
    index_dir: Path = Path("artifacts/index")
    reports_dir: Path = Path("reports")
    llm_api_key: str = Field(default="")
    model_name: str = Field(default="gpt-4o-mini")
    sla_breach_threshold_min: int = 10
    non_gold_credit_cap_inr: int = 150
    gold_credit_cap_inr: int = 250
    hard_max_credit_inr: int = 500
    high_value_order_inr: float = 2500.0
    fraud_claims_30d_limit: int = 5
    agent_timeout_sec: float = 2.5

settings = Settings()
