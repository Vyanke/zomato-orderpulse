.PHONY: data train eval serve test lint typecheck all

data:
	python -m orderpulse.data.enrich
	python -m orderpulse.features.pipeline

train:
	python -m orderpulse.models.trainer
	python -m orderpulse.rag.index

eval:
	python -m orderpulse.evaluation.model_eval
	python -m orderpulse.evaluation.rag_eval
	python -m orderpulse.evaluation.agent_eval

serve:
	uvicorn orderpulse.api.main:app --host 0.0.0.0 --port 8000

test:
	pytest -q --cov=orderpulse

typecheck:
	mypy --strict orderpulse/

lint:
	ruff check orderpulse/ tests/

all: data train eval test
