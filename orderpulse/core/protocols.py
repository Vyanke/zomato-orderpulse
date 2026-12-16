"""Protocol interfaces decoupling agent logic from concrete implementations."""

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
