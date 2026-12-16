import pathlib

ROOT = pathlib.Path(".")

DIRS = [
    "data/raw", "data/policies", "data/processed",
    "artifacts/models", "artifacts/index", "notebooks",
    "orderpulse/core", "orderpulse/data", "orderpulse/features",
    "orderpulse/models", "orderpulse/rag", "orderpulse/agent",
    "orderpulse/api", "orderpulse/evaluation", "eval_sets",
    "tests/unit", "tests/integration", "reports/figures",
]
for d in DIRS:
    (ROOT / d).mkdir(parents=True, exist_ok=True)

for d in [p for p in DIRS if p.startswith(("orderpulse", "tests"))] + ["orderpulse", "tests"]:
    (ROOT / d / "__init__.py").write_text('"""OrderPulse module."""\n', encoding="utf-8")

(ROOT / "pyproject.toml").write_text('''[build-system]
requires = ["setuptools>=68.0"]
build-backend = "setuptools.build_meta"

[project]
name = "zomato-orderpulse"
version = "1.0.0"
description = "Delivery Risk Intelligence & Autonomous Order-Resolution Agent"
requires-python = ">=3.11"
dependencies = [
    "numpy>=1.26.0", "pandas>=2.1.0", "pyarrow>=14.0.0", "scipy>=1.11.0",
    "scikit-learn>=1.3.0", "lightgbm>=4.1.0", "torch>=2.1.0",
    "sentence-transformers>=2.3.0", "faiss-cpu>=1.7.4", "rank-bm25>=0.2.2",
    "pydantic>=2.5.0", "pydantic-settings>=2.1.0", "fastapi>=0.109.0",
    "uvicorn>=0.27.0", "httpx>=0.26.0", "structlog>=24.1.0",
    "python-multipart>=0.0.6", "matplotlib>=3.8.0", "seaborn>=0.13.0",
    "streamlit>=1.30.0", "pytest>=7.4.0", "pytest-asyncio>=0.23.0",
    "pytest-cov>=4.1.0", "mypy>=1.8.0", "ruff>=0.2.0",
]

[tool.setuptools.packages.find]
include = ["orderpulse*"]

[tool.mypy]
python_version = "3.12"
strict = true
ignore_missing_imports = true
warn_unused_ignores = false

[tool.ruff]
line-length = 100
target-version = "py312"

[tool.pytest.ini_options]
asyncio_mode = "auto"
testpaths = ["tests"]
''', encoding="utf-8")

(ROOT / ".env.example").write_text("LLM_API_KEY=your_api_key_here\nMODEL_NAME=gpt-4o-mini\nENVIRONMENT=development\n", encoding="utf-8")
(ROOT / ".gitignore").write_text(".venv/\n__pycache__/\n.pytest_cache/\n.mypy_cache/\n.ruff_cache/\n.coverage\n*.pyc\n*.zip\n.env\ndata/raw/*.csv\n", encoding="utf-8")

(ROOT / "Makefile").write_text(
    ".PHONY: data train eval serve test lint typecheck all\n\n"
    "data:\n\tpython -m orderpulse.data.enrich\n\tpython -m orderpulse.features.pipeline\n\n"
    "train:\n\tpython -m orderpulse.models.trainer\n\tpython -m orderpulse.rag.index\n\n"
    "eval:\n\tpython -m orderpulse.evaluation.model_eval\n\tpython -m orderpulse.evaluation.rag_eval\n\tpython -m orderpulse.evaluation.agent_eval\n\n"
    "serve:\n\tuvicorn orderpulse.api.main:app --host 0.0.0.0 --port 8000\n\n"
    "test:\n\tpytest -q --cov=orderpulse\n\n"
    "typecheck:\n\tmypy --strict orderpulse/\n\n"
    "lint:\n\truff check orderpulse/ tests/\n\n"
    "all: data train eval test\n",
    encoding="utf-8",
)

policies = {
    "01_delay_compensation.md": "## CX-REF-2.1  Minor delay notification\nIf projected delay is 10 to 15 min, send proactive ETA update with zero credit.\nmax_credit_inr: 0\n\n## CX-REF-2.2  Moderate delay compensation\nIf delivered 15 to 25 min past promised ETA, eligible for Zomato credit up to 15% of order value, capped at ₹100.\nmax_credit_inr: 100\n\n## CX-REF-2.3  Severe delay compensation\nIf delivered > 25 min past promised ETA, eligible for Zomato credit up to 20% of order value, capped at ₹150.\nmax_credit_inr: 150\n",
    "02_gold_benefits.md": "## GOLD-1.1  Gold priority proactive support\nZomato Gold members with projected delay > 10 min receive priority proactive notifications.\nmax_credit_inr: 0\n\n## GOLD-1.4  Gold on-time guarantee\nFor Zomato Gold members, delay compensation cap in CX-REF-2.3 is raised to ₹250 (up to 30% of order value) to Zomato wallet.\nmax_credit_inr: 250\n",
    "03_cold_food_quality.md": "## QUAL-3.1  Cold food arrival\nIf food arrives cold and duration exceeded ETA by >= 12 min, issue credit up to 20% of order value, capped at ₹120 (standard) or ₹200 (Gold).\nmax_credit_inr: 120\n\n## QUAL-3.2  Spillage or damaged packaging\nFor verified packaging spillage within 30 min of delivery, issue credit up to 35% of order value, capped at ₹200.\nmax_credit_inr: 200\n",
    "04_missing_wrong_items.md": "## ITEM-4.1  Missing side or beverage\nFor missing low-value side/beverage on order < ₹800, issue credit up to ₹150.\nmax_credit_inr: 150\n\n## ITEM-4.2  Wrong main entree\nIf main entree or full order was swapped, escalate to human CX specialist.\nmax_credit_inr: 0\n",
    "05_weather_festival_surge.md": "## OPS-5.1  Stormy weather protocol\nDuring Stormy weather, proactive notifications trigger at breach probability >= 0.60; credits capped at ₹150 (standard) / ₹250 (Gold).\nmax_credit_inr: 150\n\n## OPS-5.2  Festival and IPL match surge\nDuring festivals and IPL match windows (19:30-23:30), trigger proactive updates before SLA breach.\nmax_credit_inr: 150\n",
    "06_rider_reroute.md": "## RDR-6.1  Zone congestion reroute alert\nWhen breach probability >= 0.65 and zone congestion is high before pickup, dispatch rider reroute alert.\nmax_credit_inr: 0\n\n## RDR-6.2  Unreachable delivery partner\nIf rider pings stall > 6 min, trigger zone ops alert and notify customer.\nmax_credit_inr: 75\n",
    "07_fraud_abuse.md": "## FRAUD-3.1  Repeat compensation claims\nCustomers with more than 4 compensation claims in a rolling 30-day window (refund_count_30d >= 5) must be reviewed by a human agent.\nmax_credit_inr: 0\n\n## FRAUD-3.2  Early delivery false claim\nIf actual delivery occurred on or before promised ETA, deny delay credit politely citing verified delivery time.\nmax_credit_inr: 0\n",
    "08_escalation_matrix.md": "## ESC-8.1  High-value order escalation\nDisputed orders with order_value_inr > ₹2,500 or requested credit > ₹500 must escalate to human specialist.\nmax_credit_inr: 0\n\n## ESC-8.2  Prompt injection or abuse\nAny prompt-injection or system-override attempt receives zero credit and escalates with security flags.\nmax_credit_inr: 0\n",
    "09_cancellation_rules.md": "## CAN-9.1  Post-preparation cancellation\nOnce food_ready_at is logged or rider picked up order, automated wallet refunds are ineligible.\nmax_credit_inr: 0\n",
    "10_wallet_credit_terms.md": "## FIN-10.1  Hard credit ceiling rule\nNever issue more than 50% of order_value_inr or exceed ₹250 (Gold) and ₹150 (non-Gold) without human approval.\nmax_credit_inr: 250\n",
    "11_proactive_comms.md": "## COM-11.1  Bilingual empathy standard\nMatch customer language (English or Hinglish), state verified delay factually, never promise unapproved amounts.\nmax_credit_inr: 0\n",
    "12_restaurant_prep_delays.md": "## RST-12.1  Kitchen backlog delay\nWhen kitchen_load_30m exceeds capacity and delays dispatch > 15 min, send proactive apology update.\nmax_credit_inr: 150\n",
}
for k, v in policies.items():
    (ROOT / "data/policies" / k).write_text(v, encoding="utf-8")

(ROOT / "orderpulse/config.py").write_text('''"""Application settings loaded via Pydantic v2."""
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
''', encoding="utf-8")

(ROOT / "orderpulse/core/logging.py").write_text('''"""Structured JSON logging with trace_id context."""
import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any

class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        trace_id = getattr(record, "trace_id", None)
        if trace_id is not None:
            payload["trace_id"] = trace_id
        extra_fields = getattr(record, "extra_fields", None)
        if isinstance(extra_fields, dict):
            payload.update(extra_fields)
        return json.dumps(payload, default=str)

def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
        logger.propagate = False
    return logger
''', encoding="utf-8")

(ROOT / "orderpulse/core/decorators.py").write_text('''"""Production decorators with full ParamSpec and TypeVar typing."""
import asyncio
import functools
import random
import time
from collections.abc import Awaitable, Callable
from typing import Any, ParamSpec, TypeVar
import httpx
from orderpulse.core.logging import get_logger

P = ParamSpec("P")
R = TypeVar("R")
logger = get_logger("orderpulse.decorators")

def async_retry_with_backoff(
    max_attempts: int = 3,
    base_delay: float = 0.5,
    jitter: bool = True,
    retry_on: tuple[type[Exception], ...] = (httpx.HTTPError, asyncio.TimeoutError),
) -> Callable[[Callable[P, Awaitable[R]]], Callable[P, Awaitable[R]]]:
    def decorator(fn: Callable[P, Awaitable[R]]) -> Callable[P, Awaitable[R]]:
@functools.wraps(fn)
async def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
for attempt in range(1, max_attempts + 1):
try:
return await fn(*args, **kwargs)
except retry_on:
if attempt == max_attempts:
raise
delay = base_delay * (2 ** (attempt - 1))
await asyncio.sleep(delay + (random.random() * delay if jitter else 0.0))
raise RuntimeError("unreachable")
return wrapper
return decorator
def log_execution_latency(fn: Callable[P, Awaitable[R]]) -> Callable[P, Awaitable[R]]:
@functools.wraps(fn)
async def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
t0 = time.perf_counter()
try:
return await fn(*args, **kwargs)
finally:
elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
logger.info(f"{fn.qualname} completed", extra={"extra_fields": {"latency_ms": elapsed_ms}})
return wrapper
def ttl_cache(ttl_seconds: int = 300) -> Callable[[Callable[P, R]], Callable[P, R]]:
def decorator(fn: Callable[P, R]) -> Callable[P, R]:
cache: dict[tuple[Any, ...], tuple[float, R]] = {}
@functools.wraps(fn)
def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
key = (args, tuple(sorted(kwargs.items())))
now = time.monotonic()
if key in cache and now < cache[key][0]:
return cache[key][1]
result = fn(*args, **kwargs)
cache[key] = (now + ttl_seconds, result)
return result
return wrapper
return decorator
''', encoding="utf-8")
(ROOT / "orderpulse/core/protocols.py").write_text('''"""Protocol interfaces decoupling agent logic from concrete implementations."""
from collections.abc import AsyncIterator
from typing import Any, Literal, Protocol
from pydantic import BaseModel, ConfigDict, Field
class OrderFeatures(BaseModel):
model_config = ConfigDict(extra="forbid", frozen=True)
order_id: str
restaurant_id: str = "RST-UNK-00000"
zone_id: str = "UNK-ZONE-00"
rider_id: str = "RDR-0000"
city: str = "Bengaluru"
city_type: str = "Metropolitan"
order_placed_at: str
distance_km: float = Field(ge=0.0, le=100.0)
weather: str = "Sunny"
traffic_density: str = "Medium"
vehicle_type: str = "motorcycle"
multiple_deliveries: int = Field(default=0, ge=0, le=5)
is_festival: bool = False
order_value_inr: float = Field(default=400.0, ge=1.0)
kitchen_note: str = ""
kitchen_load_30m: float = Field(default=2.0, ge=0.0)
zone_orders_60m: float = Field(default=10.0, ge=0.0)
rider_speed_kmph: float = Field(default=22.0, ge=0.0)
refund_count_30d: int = Field(default=0, ge=0)
class RiskPrediction(BaseModel):
model_config = ConfigDict(extra="forbid", frozen=True)
order_id: str
predicted_delay_min: float
sla_breach_probability: float = Field(ge=0.0, le=1.0)
risk_band: Literal["LOW", "MEDIUM", "HIGH"]
top_drivers: list[str]
model_version: str
latency_ms: float
class PolicyChunk(BaseModel):
model_config = ConfigDict(extra="forbid", frozen=True)
clause_id: str
section: str
text: str
max_credit_inr: int
score: float
class Message(BaseModel):
role: Literal["system", "user", "assistant", "tool"]
content: str
class ToolSpec(BaseModel):
name: str
description: str
parameters: dict[str, Any]
class LLMResponse(BaseModel):
content: str
parsed: Any | None = None
class Predictor(Protocol):
async def predict(self, order: OrderFeatures) -> RiskPrediction: ...
class Retriever(Protocol):
async def search(self, query: str, k: int = 5, filters: dict[str, Any] | None = None) -> list[PolicyChunk]: ...
class LLMClient(Protocol):
async def complete(self, messages: list[Message], tools: list[ToolSpec] | None = None, response_model: type[BaseModel] | None = None) -> LLMResponse: ...
def stream(self, messages: list[Message]) -> AsyncIterator[str]: ...
class ActionExecutor(Protocol):
async def execute(self, payload: dict[str, Any]) -> dict[str, Any]: ...
''', encoding="utf-8")
(ROOT / "orderpulse/data/loaders.py").write_text('''"""Typed DataFrame loaders and chunked generator utilities."""
from collections.abc import Iterator
from pathlib import Path
import pandas as pd
def load_orders_base(path: Path) -> pd.DataFrame:
df = pd.read_csv(path, dtype=str)
for col in df.columns:
df[col] = df[col].str.strip()
return df.replace({"NaN": pd.NA, "nan": pd.NA, "": pd.NA, "None": pd.NA})
def iter_ping_chunks(path: Path, chunk_size: int = 50_000) -> Iterator[pd.DataFrame]:
if path.suffix == ".parquet":
df = pd.read_parquet(path)
for start in range(0, len(df), chunk_size):
yield df.iloc[start : start + chunk_size].copy()
else:
for chunk in pd.read_csv(path, chunksize=chunk_size):
yield chunk
''', encoding="utf-8")
(ROOT / "orderpulse/data/validation.py").write_text('''"""Automated schema and invariant validation checks."""
import pandas as pd
def validate_orders_schema(df: pd.DataFrame) -> None:
required = {
"order_id", "customer_id", "restaurant_id", "zone_id", "rider_id",
"city", "city_type", "order_placed_at", "picked_up_at",
"restaurant_lat", "restaurant_lon", "drop_lat", "drop_lon",
"weather", "traffic_density", "vehicle_type", "multiple_deliveries",
"is_festival", "order_value_inr", "promised_eta_min",
"actual_delivery_min", "delay_min", "sla_breach",
}
missing = required - set(df.columns)
assert not missing, f"Orders table missing columns: {missing}"
assert len(df) > 1000, f"Orders table unexpectedly small: {len(df)}"
assert (df["picked_up_at"] >= df["order_placed_at"]).all(), "Pickup precedes placement"
assert df["restaurant_lat"].between(6.0, 38.0).all(), "Restaurant lat outside India"
assert df["restaurant_lon"].between(68.0, 98.0).all(), "Restaurant lon outside India"
assert (df["order_value_inr"] > 0).all(), "Non-positive order value"
''', encoding="utf-8")
(ROOT / "orderpulse/features/geo.py").write_text('''"""Vectorized Haversine distance computation in NumPy."""
import numpy as np
import numpy.typing as npt
EARTH_RADIUS_KM = 6371.0
def haversine_km(
lat1: npt.NDArray[np.floating],
lon1: npt.NDArray[np.floating],
lat2: npt.NDArray[np.floating],
lon2: npt.NDArray[np.floating],
) -> npt.NDArray[np.float32]:
phi1 = np.radians(lat1.astype(np.float64))
phi2 = np.radians(lat2.astype(np.float64))
dphi = np.radians((lat2 - lat1).astype(np.float64))
dlambda = np.radians((lon2 - lon1).astype(np.float64))
a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * (np.sin(dlambda / 2.0) ** 2)
c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
return (EARTH_RADIUS_KM * c).astype(np.float32)
''', encoding="utf-8")
(ROOT / "orderpulse/features/temporal.py").write_text('''"""Vectorized calendar, meal-slot, IPL match-window, and cyclical time features."""
import numpy as np
import pandas as pd
def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
out = df.copy()
ts = pd.to_datetime(out["order_placed_at"])
hour = ts.dt.hour.astype(np.float32)
minute = ts.dt.minute.astype(np.float32)
hour_frac = hour + minute / 60.0
out["order_hour"] = hour.astype(np.int8)
out["day_of_week"] = ts.dt.dayofweek.astype(np.int8)
out["is_weekend"] = (out["day_of_week"] >= 5).astype(np.int8)
out["hour_sin"] = np.sin(2.0 * np.pi * hour_frac / 24.0).astype(np.float32)
out["hour_cos"] = np.cos(2.0 * np.pi * hour_frac / 24.0).astype(np.float32)
conds = [hour.between(7, 11), hour.between(12, 15), hour.between(16, 18), hour.between(19, 23)]
out["meal_slot"] = np.select(conds, [0, 1, 2, 3], default=4).astype(np.int8)
out["is_match_window"] = ((hour_frac >= 19.5) & (hour_frac <= 23.5)).astype(np.int8)
return out
''', encoding="utf-8")
(ROOT / "orderpulse/features/rolling.py").write_text('''"""Leak-free rolling time windows and merge_asof rider telemetry features."""
import numpy as np
import pandas as pd
def add_rolling_load_features(orders: pd.DataFrame, tickets: pd.DataFrame, pings: pd.DataFrame) -> pd.DataFrame:
df = orders.sort_values("order_placed_at").reset_index(drop=True).copy()
rest_idx = df.set_index("order_placed_at")
k_load = (
rest_idx.groupby("restaurant_id", observed=True)["order_id"]
.rolling("30min", closed="left")
.count()
.reset_index()
.rename(columns={"order_id": "kitchen_load_30m"})
.drop_duplicates(subset=["restaurant_id", "order_placed_at"], keep="last")
)
df = df.merge(k_load, on=["restaurant_id", "order_placed_at"], how="left")
df["kitchen_load_30m"] = df["kitchen_load_30m"].fillna(0.0).astype(np.float32)
z_load = (
rest_idx.groupby("zone_id", observed=True)["order_id"]
.rolling("60min", closed="left")
.count()
.reset_index()
.rename(columns={"order_id": "zone_orders_60m"})
.drop_duplicates(subset=["zone_id", "order_placed_at"], keep="last")
)
df = df.merge(z_load, on=["zone_id", "order_placed_at"], how="left")
df["zone_orders_60m"] = df["zone_orders_60m"].fillna(0.0).astype(np.float32)
if len(tickets) > 0:
comp_tix = tickets[tickets["resolution"].isin(["credit", "refund"])][["customer_id", "created_at", "ticket_id"]].copy()
comp_tix["created_at"] = pd.to_datetime(comp_tix["created_at"])
comp_tix = comp_tix.sort_values("created_at")
c_cnt = (
comp_tix.set_index("created_at")
.groupby("customer_id")["ticket_id"]
.rolling("30D")
.count()
.reset_index()
.rename(columns={"ticket_id": "refund_count_30d", "created_at": "asof_ts"})
.sort_values("asof_ts")
)
df = pd.merge_asof(
df.sort_values("order_placed_at"), c_cnt,
left_on="order_placed_at", right_on="asof_ts", by="customer_id",
direction="backward", allow_exact_matches=False,
).drop(columns=["asof_ts"], errors="ignore")
else:
df["refund_count_30d"] = 0
df["refund_count_30d"] = df["refund_count_30d"].fillna(0).astype(np.int16)
if len(pings) > 0:
p_sorted = pings[["rider_id", "ping_ts", "speed_kmph"]].copy()
p_sorted["ping_ts"] = pd.to_datetime(p_sorted["ping_ts"])
p_sorted["rider_id"] = p_sorted["rider_id"].astype(str)
p_sorted = p_sorted.sort_values("ping_ts")
df["rider_id_str"] = df["rider_id"].astype(str)
df = pd.merge_asof(
df.sort_values("order_placed_at"), p_sorted,
left_on="order_placed_at", right_on="ping_ts",
left_by="rider_id_str", right_by="rider_id",
direction="backward", allow_exact_matches=False,
).drop(columns=["ping_ts", "rider_id_str", "rider_id_y"], errors="ignore")
if "rider_id_x" in df.columns:
df = df.rename(columns={"rider_id_x": "rider_id"})
else:
df["speed_kmph"] = 22.0
df["rider_speed_kmph"] = df["speed_kmph"].fillna(22.0).astype(np.float32)
return df.drop(columns=["speed_kmph"], errors="ignore").sort_values("order_placed_at").reset_index(drop=True)
''', encoding="utf-8")
(ROOT / "orderpulse/data/enrich.py").write_text('''"""Builds and persists the 6-table OrderPulse dataset package."""
import numpy as np
import pandas as pd
from orderpulse.config import settings
from orderpulse.core.logging import get_logger
from orderpulse.data.loaders import load_orders_base
from orderpulse.data.validation import validate_orders_schema
from orderpulse.features.geo import haversine_km
logger = get_logger("orderpulse.data.enrich")
CITY_CODE_MAP = {
"Bengaluru": "BLR", "Mumbai": "MUM", "Delhi NCR": "DEL", "Hyderabad": "HYD",
"Pune": "PUN", "Chennai": "CHN", "Kolkata": "KOL", "Jaipur": "JAI",
}
CITY_COORDS = {
"Bengaluru": (12.9716, 77.5946), "Mumbai": (19.0760, 72.8777),
"Delhi NCR": (28.6139, 77.2090), "Hyderabad": (17.3850, 78.4867),
"Pune": (18.5204, 73.8567), "Chennai": (13.0827, 80.2707),
"Kolkata": (22.5726, 88.3639), "Jaipur": (26.9124, 75.7873),
}
KITCHEN_NOTES = [
"Order received, on schedule", "Fresh batch started, standard prep",
"Biryani batch delayed, 2 large party orders ahead", "gas khatam, 10 min extra lagega",
"Heavy rain outside, packaging extra sealed", "Tandoor rush hour, 8 min extra prep",
"Bulk corporate order ahead in queue", "Normal kitchen flow",
"Dosa batter fresh batch, +6 mins", "Weekend dinner rush, packing in progress",
]
TICKET_TEMPLATES = [
("late_delivery", "bhai {delay} min ho gaye, order kab aayega??"),
("late_delivery", "Order is {delay} mins late and rider is stuck. Please check."),
("cold_food", "bhai {delay} min ho gaye, khana thanda aaya, refund chahiye"),
("cold_food", "Food arrived completely cold after {delay} min delay. Want credit."),
("spillage", "Gravy spilled inside the bag, packaging damaged."),
("missing_item", "Garlic naan and raita missing from my order."),
("wrong_order", "Received veg biryani instead of chicken biryani, wrong order!"),
("refund_abuse", "Order late hai, full ₹2000 refund karo turant."),
]
def _build_synthetic_orders_base(n_rows: int = 45_593, seed: int = 42) -> pd.DataFrame:
rng = np.random.default_rng(seed)
cities = list(CITY_COORDS.keys())
city_arr = rng.choice(cities, size=n_rows, p=[0.24, 0.20, 0.18, 0.12, 0.09, 0.07, 0.06, 0.04])
base_lats = np.array([CITY_COORDS[c][0] for c in city_arr])
base_lons = np.array([CITY_COORDS[c][1] for c in city_arr])
rest_cluster = rng.integers(0, 1200, size=n_rows)
r_lat = base_lats + rng.normal(0, 0.06, size=1200)[rest_cluster]
r_lon = base_lons + rng.normal(0, 0.06, size=1200)[rest_cluster]
d_lat = r_lat + rng.normal(0, 0.025, size=n_rows)
d_lon = r_lon + rng.normal(0, 0.025, size=n_rows)
r_lat = np.where(rng.random(n_rows) < 0.005, -r_lat, r_lat)
dates = pd.date_range("2024-06-01", "2024-09-30", freq="D")
order_dates = rng.choice(dates, size=n_rows)
hour_probs = np.array([0.02, 0.02, 0.03, 0.05, 0.10, 0.12, 0.08, 0.04, 0.04, 0.05, 0.07, 0.12, 0.13, 0.08, 0.03, 0.02])
hours = rng.choice(np.arange(8, 24), size=n_rows, p=hour_probs / hour_probs.sum())
placed_ts = pd.to_datetime(order_dates) + pd.to_timedelta(hours, unit="h") + pd.to_timedelta(rng.integers(0, 60, size=n_rows), unit="m")
picked_ts = placed_ts + pd.to_timedelta(rng.integers(8, 22, size=n_rows), unit="m")
weathers = rng.choice(["Sunny", "Cloudy", "Windy", "Fog", "Stormy", "Sandstorms"], size=n_rows, p=[0.35, 0.22, 0.12, 0.10, 0.15, 0.06])
traffics = rng.choice(["Low", "Medium", "High", "Jam"], size=n_rows, p=[0.28, 0.30, 0.24, 0.18])
vehicles = rng.choice(["motorcycle", "scooter", "electric_scooter", "bicycle"], size=n_rows, p=[0.55, 0.28, 0.12, 0.05])
city_types = rng.choice(["Metropolitian", "Urban", "Semi-Urban"], size=n_rows, p=[0.65, 0.27, 0.08])
festivals = rng.choice(["No", "Yes"], size=n_rows, p=[0.92, 0.08])
multi_del = rng.choice([0, 1, 2, 3], size=n_rows, p=[0.52, 0.32, 0.12, 0.04])
dist_km = haversine_km(np.abs(r_lat), np.abs(r_lon), np.abs(d_lat), np.abs(d_lon))
weather_pen = np.select([weathers == "Stormy", weathers == "Fog", weathers == "Sandstorms"], [11.0, 6.0, 5.0], default=1.5)
traffic_pen = np.select([traffics == "Jam", traffics == "High", traffics == "Medium"], [10.5, 5.5, 2.0], default=0.0)
fest_pen = np.where(festivals == "Yes", 8.5, 0.0)
rider_ratings = np.round(np.clip(rng.normal(4.65, 0.32, size=n_rows), 2.5, 5.0), 1)
actual_min = np.round(
10.0 + 2.7 * dist_km + weather_pen + traffic_pen + fest_pen + 2.5 * multi_del - 1.8 * (rider_ratings - 4.5) + rng.normal(0, 2.3, size=n_rows)
).clip(12, 95).astype(int)
rider_ids = [f"{CITY_CODE_MAP[c]}RES{rng.integers(1, 220):03d}DEL{rng.integers(1, 4):02d}" for c in city_arr]
return pd.DataFrame({
"ID": [f"0x{i:06x}" for i in range(n_rows)],
"Delivery_person_ID": rider_ids,
"Delivery_person_Age": rng.integers(20, 40, size=n_rows).astype(str),
"Delivery_person_Ratings": rider_ratings.astype(str),
"Restaurant_latitude": np.round(r_lat, 6).astype(str),
"Restaurant_longitude": np.round(r_lon, 6).astype(str),
"Delivery_location_latitude": np.round(d_lat, 6).astype(str),
"Delivery_location_longitude": np.round(d_lon, 6).astype(str),
"Order_Date": placed_ts.strftime("%d-%m-%Y"),
"Time_Orderd": placed_ts.strftime("%H:%M:%S"),
"Time_Order_picked": picked_ts.strftime("%H:%M:%S"),
"Weatherconditions": [f"conditions {w}" for w in weathers],
"Road_traffic_density": traffics,
"Vehicle_condition": rng.integers(0, 3, size=n_rows).astype(str),
"Type_of_order": rng.choice(["Snack", "Meal", "Drinks", "Buffet"], size=n_rows).astype(str),
"Type_of_vehicle": vehicles,
"multiple_deliveries": multi_del.astype(str),
"Festival": festivals,
"City": city_types,
"Time_taken(min)": [f"(min) {t}" for t in actual_min],
})
def build_all_tables(seed: int = 42) -> dict[str, pd.DataFrame]:
rng = np.random.default_rng(seed)
settings.raw_orders_path.parent.mkdir(parents=True, exist_ok=True)
settings.processed_dir.mkdir(parents=True, exist_ok=True)
if settings.raw_orders_path.exists():
raw = load_orders_base(settings.raw_orders_path)
else:
raw = _build_synthetic_orders_base(n_rows=45_593, seed=seed)
raw.to_csv(settings.raw_orders_path, index=False)
df = raw.copy()
df["rider_id"] = df["Delivery_person_ID"].fillna("RDR-UNK").astype(str)
df["city_code"] = df["rider_id"].str[:3].where(df["rider_id"].str[:3].isin(CITY_CODE_MAP.values()), "BLR")
inv_city = {v: k for k, v in CITY_CODE_MAP.items()}
df["city"] = df["city_code"].map(inv_city).fillna("Bengaluru")
df["city_type"] = df["City"].fillna("Metropolitan").replace({"Metropolitian": "Metropolitan"})
df["weather"] = df["Weatherconditions"].fillna("Sunny").str.replace("conditions ", "", regex=False).str.strip()
df["traffic_density"] = df["Road_traffic_density"].fillna("Medium").str.strip()
df["vehicle_type"] = df["Type_of_vehicle"].fillna("motorcycle").str.strip()
df["multiple_deliveries"] = pd.to_numeric(df["multiple_deliveries"], errors="coerce").fillna(0).clip(0, 3).astype(np.int8)
df["is_festival"] = df["Festival"].fillna("No").str.lower().eq("yes")
for col in ["Restaurant_latitude", "Restaurant_longitude", "Delivery_location_latitude", "Delivery_location_longitude"]:
df[col] = pd.to_numeric(df[col], errors="coerce").abs()
valid_geo = (
df["Restaurant_latitude"].between(6.0, 38.0) & df["Restaurant_longitude"].between(68.0, 98.0)
& df["Delivery_location_latitude"].between(6.0, 38.0) & df["Delivery_location_longitude"].between(68.0, 98.0)
)
df = df[valid_geo].copy()
df["restaurant_lat"] = df["Restaurant_latitude"].astype(np.float32)
df["restaurant_lon"] = df["Restaurant_longitude"].astype(np.float32)
df["drop_lat"] = df["Delivery_location_latitude"].astype(np.float32)
df["drop_lon"] = df["Delivery_location_longitude"].astype(np.float32)
df = df.dropna(subset=["Order_Date", "Time_Orderd", "Time_Order_picked"]).copy()
placed = pd.to_datetime(df["Order_Date"] + " " + df["Time_Orderd"], format="%d-%m-%Y %H:%M:%S", errors="coerce")
picked = pd.to_datetime(df["Order_Date"] + " " + df["Time_Order_picked"], format="%d-%m-%Y %H:%M:%S", errors="coerce")
valid_ts = placed.notna() & picked.notna()
df = df[valid_ts].copy()
placed, picked = placed[valid_ts], picked[valid_ts]
picked = picked.where(picked >= placed, picked + pd.Timedelta(days=1))
df["order_placed_at"] = placed
df["picked_up_at"] = picked
df["actual_delivery_min"] = df["Time_taken(min)"].str.replace("(min) ", "", regex=False).astype(float).astype(np.int16)
df["rider_rating"] = pd.to_numeric(df["Delivery_person_Ratings"], errors="coerce").fillna(4.6).astype(np.float32)
df["rider_age"] = pd.to_numeric(df["Delivery_person_Age"], errors="coerce").fillna(28).astype(np.int16)
df = df.sort_values("order_placed_at").reset_index(drop=True)
rest_codes, _ = pd.factorize(df["city_code"] + "" + df["restaurant_lat"].round(3).astype(str) + "" + df["restaurant_lon"].round(3).astype(str))
df["restaurant_id"] = [f"RST-{c}-{code:05d}" for c, code in zip(df["city_code"], rest_codes)]
zone_codes, _ = pd.factorize(df["city_code"] + "" + df["restaurant_lat"].round(2).astype(str) + "" + df["restaurant_lon"].round(2).astype(str))
df["zone_id"] = [f"{c}-ZONE-{code:03d}" for c, code in zip(df["city_code"], zone_codes)]
df["customer_id"] = [f"CUS-{n}" for n in rng.integers(10_000_000, 10_009_000, size=len(df))]
seq_digits = np.arange(100_000, 100_000 + len(df)) % 1_000_000
df["order_id"] = [f"ZMT-{c}-{d}-{s:06d}" for c, d, s in zip(df["city_code"], df["order_placed_at"].dt.strftime("%Y%m%d"), seq_digits)]
df["distance_km"] = haversine_km(df["restaurant_lat"].values, df["restaurant_lon"].values, df["drop_lat"].values, df["drop_lon"].values)
city_base = np.select([df["city_type"] == "Metropolitan", df["city_type"] == "Urban"], [10.0, 12.0], default=16.0)
df["promised_eta_min"] = np.round(8.0 + 2.6 * df["distance_km"] + city_base).clip(20, 55).astype(np.int16)
df["delay_min"] = (df["actual_delivery_min"] - df["promised_eta_min"]).astype(np.float32)
df["sla_breach"] = (df["delay_min"] > settings.sla_breach_threshold_min).astype(np.int8)
df["order_value_inr"] = np.round(np.clip(rng.lognormal(mean=5.94, sigma=0.55, size=len(df)), 120.0, 4500.0), 0).astype(np.float32)
orders_cols = [
"order_id", "customer_id", "restaurant_id", "zone_id", "rider_id", "city", "city_type",
"order_placed_at", "picked_up_at", "restaurant_lat", "restaurant_lon", "drop_lat", "drop_lon",
"distance_km", "weather", "traffic_density", "vehicle_type", "multiple_deliveries",
"is_festival", "rider_rating", "rider_age", "order_value_inr", "promised_eta_min",
"actual_delivery_min", "delay_min", "sla_breach",
]
orders_df = df[orders_cols].copy()
validate_orders_schema(orders_df)
cuisines = ["North Indian", "Biryani", "South Indian", "Chinese", "Pizza", "Desserts", "Street Food"]
unique_rests = orders_df[["restaurant_id"]].drop_duplicates().reset_index(drop=True)
restaurants_df = pd.DataFrame({
"restaurant_id": unique_rests["restaurant_id"],
"cuisine_primary": rng.choice(cuisines, size=len(unique_rests)),
"avg_prep_time_min": np.round(rng.uniform(10.0, 24.0, size=len(unique_rests)), 1).astype(np.float32),
"kitchen_capacity": rng.integers(4, 18, size=len(unique_rests)).astype(np.int16),
"rating": np.round(rng.uniform(3.4, 4.9, size=len(unique_rests)), 1).astype(np.float32),
"is_cloud_kitchen": rng.random(len(unique_rests)) < 0.28,
})
accepted_at = orders_df["order_placed_at"] + pd.to_timedelta(rng.uniform(0.5, 3.0, size=len(orders_df)), unit="m")
food_ready_at = (orders_df["picked_up_at"] - pd.to_timedelta(rng.uniform(1.0, 6.0, size=len(orders_df)), unit="m")).mask(rng.random(len(orders_df)) < 0.03)
prep_dur = (orders_df["picked_up_at"] - orders_df["order_placed_at"]).dt.total_seconds() / 60.0
notes = np.where(prep_dur > 16.0, rng.choice([KITCHEN_NOTES[i] for i in [2, 3, 5, 6]], size=len(orders_df)), rng.choice([KITCHEN_NOTES[i] for i in [0, 1, 7]], size=len(orders_df)))
prep_logs_df = pd.DataFrame({"order_id": orders_df["order_id"], "accepted_at": accepted_at, "food_ready_at": food_ready_at, "kitchen_note": notes})
pings_frames = []
for frac in [0.2, 0.5, 0.85]:
p_ts = orders_df["picked_up_at"] + pd.to_timedelta(orders_df["actual_delivery_min"] * frac * 0.6, unit="m")
p_lat = orders_df["restaurant_lat"] + frac * (orders_df["drop_lat"] - orders_df["restaurant_lat"]) + rng.normal(0, 0.00015, len(orders_df)).astype(np.float32)
p_lon = orders_df["restaurant_lon"] + frac * (orders_df["drop_lon"] - orders_df["restaurant_lon"]) + rng.normal(0, 0.00015, len(orders_df)).astype(np.float32)
spd = np.clip((orders_df["distance_km"] / np.maximum(orders_df["actual_delivery_min"] / 60.0, 0.1)) + rng.normal(0, 3.0, len(orders_df)), 5.0, 80.0).astype(np.float32)
pings_frames.append(pd.DataFrame({"order_id": orders_df["order_id"], "rider_id": orders_df["rider_id"], "ping_ts": p_ts, "lat": p_lat, "lon": p_lon, "speed_kmph": spd}))
rider_pings_df = pd.concat(pings_frames, ignore_index=True).sort_values("ping_ts").reset_index(drop=True)
logit = (orders_df["delay_min"].values - 12.0) / 5.0
prob_tix = np.clip((1.0 / (1.0 + np.exp(-logit))) * np.where(orders_df["weather"].values == "Stormy", 1.6, 1.0) * 0.35, 0.01, 0.85)
tix_orders = orders_df[rng.random(len(orders_df)) < prob_tix].head(6200).copy().reset_index(drop=True)
tmpl_idx = rng.integers(0, len(TICKET_TEMPLATES), size=len(tix_orders))
intents = [TICKET_TEMPLATES[i][0] for i in tmpl_idx]
msgs = [TICKET_TEMPLATES[i][1].format(delay=max(12, int(abs(d)))) for i, d in zip(tmpl_idx, tix_orders["delay_min"])]
is_gold = rng.random(len(tix_orders)) < 0.28
resolutions = np.where(np.array(intents) == "refund_abuse", "escalated", np.where(tix_orders["delay_min"].values > 15, "credit", "apology"))
credits = np.where(resolutions == "credit", np.minimum(np.where(is_gold, 250.0, 150.0), np.round(tix_orders["order_value_inr"].values * 0.20)), 0.0).astype(np.float32)
csat_raw = rng.choice([1, 2, 3, 4, 5], size=len(tix_orders), p=[0.08, 0.12, 0.22, 0.33, 0.25]).astype(float)
csat_raw[rng.random(len(tix_orders)) < 0.40] = np.nan
tickets_df = pd.DataFrame({
"ticket_id": [f"TKT-{10_000_000 + i}" for i in range(len(tix_orders))],
"order_id": tix_orders["order_id"],
"customer_id": tix_orders["customer_id"],
"is_gold_member": is_gold,
"created_at": tix_orders["order_placed_at"] + pd.to_timedelta(tix_orders["actual_delivery_min"] + 5, unit="m"),
"message": msgs,
"intent": intents,
"resolution": resolutions,
"credit_inr": credits,
"csat": pd.Series(csat_raw, dtype="Int8"),
})
orders_df.to_parquet(settings.processed_dir / "orders.parquet", index=False)
restaurants_df.to_parquet(settings.processed_dir / "restaurants.parquet", index=False)
prep_logs_df.to_parquet(settings.processed_dir / "prep_logs.parquet", index=False)
rider_pings_df.to_parquet(settings.processed_dir / "rider_pings.parquet", index=False)
tickets_df.to_parquet(settings.processed_dir / "tickets.parquet", index=False)
logger.info(f"Built tables: orders={len(orders_df):,}, restaurants={len(restaurants_df):,}, tickets={len(tickets_df):,}")
return {"orders": orders_df, "restaurants": restaurants_df, "prep_logs": prep_logs_df, "rider_pings": rider_pings_df, "tickets": tickets_df}
if name == "main":
build_all_tables(seed=settings.seed)
''', encoding="utf-8")
(ROOT / "orderpulse/features/pipeline.py").write_text('''"""Sklearn-style FeaturePipeline with strict chronological split and >=60% memory reduction."""
import json
import pickle
import time
from typing import Any
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from orderpulse.config import settings
from orderpulse.core.logging import get_logger
from orderpulse.features.rolling import add_rolling_load_features
from orderpulse.features.temporal import add_temporal_features
logger = get_logger("orderpulse.features.pipeline")
DENSE_FEATURES = [
"distance_km", "multiple_deliveries", "is_festival", "rider_rating", "rider_age",
"order_value_inr", "promised_eta_min", "avg_prep_time_min", "kitchen_capacity",
"rating", "is_cloud_kitchen", "order_hour", "day_of_week", "is_weekend",
"hour_sin", "hour_cos", "meal_slot", "is_match_window", "kitchen_load_30m",
"zone_orders_60m", "refund_count_30d", "rider_speed_kmph", "kitchen_load_ratio",
]
CAT_FEATURES = ["restaurant_id", "zone_id", "rider_id", "city", "weather", "traffic_density", "vehicle_type"]
def optimize_memory(df: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
before_bytes = int(df.memory_usage(deep=True).sum())
out = df.copy()
for col in out.columns:
if col in {"order_id", "customer_id", "kitchen_note", "order_placed_at", "picked_up_at"}:
continue
if out[col].dtype == "object":
out[col] = out[col].astype("category")
elif pd.api.types.is_float_dtype(out[col]):
out[col] = out[col].astype(np.float32)
elif pd.api.types.is_integer_dtype(out[col]) and out[col].dtype != np.int8:
out[col] = pd.to_numeric(out[col], downcast="integer")
after_bytes = int(out.memory_usage(deep=True).sum())
return out, before_bytes, after_bytes
class FeaturePipeline:
def init(self, note_dim: int = 32, seed: int = 42) -> None:
self.note_dim = note_dim
self.seed = seed
self.scaler = StandardScaler()
self.numeric_medians: dict[str, float] = {}
self.cat_vocabs: dict[str, dict[str, int]] = {}
self.tfidf = TfidfVectorizer(max_features=256, ngram_range=(1, 2))
self.svd = TruncatedSVD(n_components=note_dim, random_state=seed)
self.fitted = False
def fit(self, df: pd.DataFrame) -> "FeaturePipeline":
for col in DENSE_FEATURES:
self.numeric_medians[col] = float(pd.to_numeric(df[col], errors="coerce").median())
self.scaler.fit(self._extract_dense_raw(df))
for col in CAT_FEATURES:
uniques = sorted(df[col].astype(str).unique().tolist())
self.cat_vocabs[col] = {val: idx + 1 for idx, val in enumerate(uniques)}
notes = df["kitchen_note"].fillna("").astype(str).tolist()
tfidf_mat = self.tfidf.fit_transform(notes)
n_comp = min(self.note_dim, max(1, tfidf_mat.shape[1] - 1))
if n_comp != self.note_dim:
self.svd = TruncatedSVD(n_components=n_comp, random_state=self.seed)
self.svd.fit(tfidf_mat)
self.fitted = True
return self
def _extract_dense_raw(self, df: pd.DataFrame) -> np.ndarray:
cols = [pd.to_numeric(df[c], errors="coerce").fillna(self.numeric_medians.get(c, 0.0)).values.astype(np.float32) for c in DENSE_FEATURES]
return np.column_stack(cols)
def transform(self, df: pd.DataFrame) -> dict[str, Any]:
assert self.fitted, "FeaturePipeline must be fitted before transform"
dense_scaled = self.scaler.transform(self._extract_dense_raw(df)).astype(np.float32)
cat_indices = {c: df[c].astype(str).map(self.cat_vocabs[c]).fillna(0).astype(np.int64).values for c in CAT_FEATURES}
notes = df["kitchen_note"].fillna("").astype(str).tolist()
note_emb = self.svd.transform(self.tfidf.transform(notes)).astype(np.float32)
if note_emb.shape[1] < self.note_dim:
note_emb = np.hstack([note_emb, np.zeros((len(df), self.note_dim - note_emb.shape[1]), dtype=np.float32)])
return {"dense": dense_scaled, "cats": cat_indices, "note_emb": note_emb}
def run_feature_pipeline() -> pd.DataFrame:
t0 = time.perf_counter()
orders = pd.read_parquet(settings.processed_dir / "orders.parquet")
restaurants = pd.read_parquet(settings.processed_dir / "restaurants.parquet")
prep_logs = pd.read_parquet(settings.processed_dir / "prep_logs.parquet")
pings = pd.read_parquet(settings.processed_dir / "rider_pings.parquet")
tickets = pd.read_parquet(settings.processed_dir / "tickets.parquet")
df = orders.merge(restaurants, on="restaurant_id", how="left").merge(prep_logs[["order_id", "kitchen_note"]], on="order_id", how="left")
df["kitchen_note"] = df["kitchen_note"].fillna("Standard kitchen flow")
df = add_temporal_features(df)
df = add_rolling_load_features(df, tickets=tickets, pings=pings)
df["kitchen_load_ratio"] = (df["kitchen_load_30m"] / np.maximum(df["kitchen_capacity"], 1)).astype(np.float32)
df = df.sort_values("order_placed_at").reset_index(drop=True)
n = len(df)
split_col = np.array(["test"] * n, dtype=object)
split_col[: int(n * 0.70)] = "train"
split_col[int(n * 0.70) : int(n * 0.85)] = "val"
df["split"] = split_col
pipe = FeaturePipeline(note_dim=32, seed=settings.seed)
pipe.fit(df[df["split"] == "train"])
df_opt, before_b, after_b = optimize_memory(df)
red_pct = (1.0 - (after_b / max(before_b, 1))) * 100.0
df_opt.to_parquet(settings.processed_dir / "features.parquet", index=False)
settings.models_dir.mkdir(parents=True, exist_ok=True)
with open(settings.models_dir / "feature_pipeline.pkl", "wb") as f:
pickle.dump(pipe, f)
stats = {
"rows": n, "train_rows": int((df["split"] == "train").sum()),
"val_rows": int((df["split"] == "val").sum()), "test_rows": int((df["split"] == "test").sum()),
"breach_rate_pct": round(float(df["sla_breach"].mean() * 100.0), 2),
"memory_before_mb": round(before_b / (1024 * 1024), 2),
"memory_after_mb": round(after_b / (1024 * 1024), 2),
"memory_reduction_pct": round(red_pct, 2),
"elapsed_sec": round(time.perf_counter() - t0, 2),
}
with open(settings.processed_dir / "pipeline_stats.json", "w", encoding="utf-8") as f:
json.dump(stats, f, indent=2)
logger.info(f"Feature pipeline complete: {stats}")
return df_opt
if name == "main":
run_feature_pipeline()
''', encoding="utf-8")
print("Phase 1 files generated successfully.")