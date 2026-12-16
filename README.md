# Zomato OrderPulse: Delivery Risk Intelligence & Autonomous Order-Resolution Agent

Production ML + Hybrid Policy RAG + Guardrailed Autonomous Order-Resolution System built in Python 3.12.

## Quickstart
```bash
pip install -e .
python -m orderpulse.data.enrich
python -m orderpulse.features.pipeline
python -m orderpulse.models.trainer
python -m orderpulse.rag.index
python -m orderpulse.evaluation.model_eval
python -m orderpulse.evaluation.rag_eval
python -m orderpulse.evaluation.agent_eval
pytest -q --cov=orderpulse
uvicorn orderpulse.api.main:app --host 0.0.0.0 --port 8000
```
