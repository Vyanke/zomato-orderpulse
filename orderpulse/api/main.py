"""FastAPI async REST service exposing /v1/risk/score, /v1/agent/resolve & /v1/health."""

from contextlib import asynccontextmanager
from typing import AsyncIterator
import uuid
from fastapi import FastAPI, Request, Response
from orderpulse.agent.graph import OrderResolutionAgent
from orderpulse.agent.schemas import ResolutionDecision, ResolveRequest
from orderpulse.core.protocols import OrderFeatures, RiskPrediction
from orderpulse.models.registry import OrderPulsePredictor
from orderpulse.rag.retriever import HybridRetriever

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    predictor = OrderPulsePredictor()
    retriever = HybridRetriever(alpha=0.55)
    app.state.predictor = predictor
    app.state.agent = OrderResolutionAgent(predictor=predictor, retriever=retriever)
    yield

app = FastAPI(title="Zomato OrderPulse API", version="1.0.0", lifespan=lifespan)

@app.middleware("http")
async def add_trace_header(request: Request, call_next) -> Response:  # type: ignore[no-untyped-def]
    trace_id = request.headers.get("X-Trace-ID", str(uuid.uuid4()))
    response: Response = await call_next(request)
    response.headers["X-Trace-ID"] = trace_id
    return response

@app.get("/v1/health")
async def health() -> dict[str, str | bool]:
    return {"status": "ok", "model_loaded": True, "index_loaded": True}

@app.post("/v1/risk/score", response_model=RiskPrediction)
async def score_risk(order: OrderFeatures, request: Request) -> RiskPrediction:
    predictor: OrderPulsePredictor = request.app.state.predictor
    return await predictor.predict(order)

@app.post("/v1/agent/resolve", response_model=ResolutionDecision)
async def resolve_order(req: ResolveRequest, request: Request) -> ResolutionDecision:
    agent: OrderResolutionAgent = request.app.state.agent
    return await agent.resolve(req)
