"""Typed tool registry & Strategy pattern ActionExecutors for OrderPulse Agent."""

from typing import Any
from orderpulse.agent.schemas import ToolCallRecord
from orderpulse.core.protocols import OrderFeatures
from orderpulse.models.registry import OrderPulsePredictor
from orderpulse.rag.retriever import HybridRetriever

class OrderPulseToolbox:
    def __init__(self, predictor: OrderPulsePredictor, retriever: HybridRetriever) -> None:
        self.predictor = predictor
        self.retriever = retriever

    async def get_order_risk(self, order: OrderFeatures, trace: list[ToolCallRecord]) -> dict[str, Any]:
        pred = await self.predictor.predict(order)
        res = pred.model_dump()
        trace.append(ToolCallRecord(tool_name="get_order_risk", args={"order_id": order.order_id}, result=res))
        return res

    async def search_policy(self, query: str, k: int, trace: list[ToolCallRecord]) -> list[dict[str, Any]]:
        chunks = await self.retriever.search(query=query, k=k)
        res = [c.model_dump() for c in chunks]
        trace.append(ToolCallRecord(tool_name="search_policy", args={"query": query, "k": k}, result={"clauses": [c["clause_id"] for c in res]}))
        return res

    async def get_customer_history(self, customer_id: str, is_gold: bool, refund_count_30d: int, trace: list[ToolCallRecord]) -> dict[str, Any]:
        res = {"customer_id": customer_id, "is_gold_member": is_gold, "refund_count_30d": refund_count_30d}
        trace.append(ToolCallRecord(tool_name="get_customer_history", args={"customer_id": customer_id}, result=res))
        return res

    async def execute_action(self, action: str, payload: dict[str, Any], trace: list[ToolCallRecord]) -> dict[str, Any]:
        tool_map = {
            "PROACTIVE_ETA_UPDATE": "send_proactive_notification",
            "REROUTE_RIDER_ALERT": "send_proactive_notification",
            "ISSUE_CREDIT_COUPON": "issue_credit_coupon",
            "ESCALATE_HUMAN": "escalate_to_human",
        }
        tool_name = tool_map.get(action, "send_proactive_notification")
        res = {"status": "executed", "action": action, **payload}
        trace.append(ToolCallRecord(tool_name=tool_name, args=payload, result=res))
        return res
