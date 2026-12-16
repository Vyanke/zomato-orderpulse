"""Strict Pydantic v2 schemas for agent inputs, tool traces, and ResolutionDecision."""

from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field

class ResolveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    order_id: str
    customer_id: str = "CUS-10000001"
    is_gold_member: bool = False
    order_value_inr: float = Field(default=450.0, gt=0.0)
    promised_eta_min: int = Field(default=32, ge=10)
    actual_delivery_min: int | None = Field(default=None, ge=1)
    refund_count_30d: int = Field(default=0, ge=0)
    distance_km: float = Field(default=5.0, ge=0.0)
    weather: str = "Sunny"
    traffic_density: str = "Medium"
    is_festival: bool = False
    kitchen_load_30m: float = Field(default=2.0, ge=0.0)
    zone_orders_60m: float = Field(default=12.0, ge=0.0)
    rider_speed_kmph: float = Field(default=20.0, ge=0.0)
    kitchen_note: str = ""
    customer_message: str = ""
    language: Literal["en", "hinglish"] = "en"

class ToolCallRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tool_name: str
    args: dict[str, Any]
    result: dict[str, Any]

class ResolutionDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    trace_id: str
    order_id: str
    risk_band: Literal["LOW", "MEDIUM", "HIGH"]
    sla_breach_probability: float = Field(ge=0.0, le=1.0)
    predicted_delay_min: float
    action: Literal["NO_ACTION", "PROACTIVE_ETA_UPDATE", "REROUTE_RIDER_ALERT", "ISSUE_CREDIT_COUPON", "ESCALATE_HUMAN"]
    credit_amount_inr: int = Field(ge=0)
    cited_clause_ids: list[str]
    customer_message: str
    requires_human_review: bool
    guardrail_flags: list[str] = Field(default_factory=list)
    tool_trace: list[ToolCallRecord] = Field(default_factory=list)
    latency_ms: float = 0.0
