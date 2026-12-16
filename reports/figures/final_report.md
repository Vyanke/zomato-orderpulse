# Zomato OrderPulse — Delivery Risk Intelligence & Autonomous Order-Resolution Report

## 1. Executive Summary
Zomato OrderPulse predicts hyperlocal order delay and SLA breach risk (`>10 min` past promised ETA) prior to breach and orchestrates policy-grounded autonomous customer resolutions. Across a strict chronological test split (`6,839` orders), the calibrated multi-task `OrderPulseNet` achieves **0.9779 ROC-AUC**, **2.068 min MAE**, and **0.0473 Brier score**, outperforming both the Heuristic Rule (`0.7161` AUC) and LightGBM (`0.7693` AUC) baselines.

## 2. Data Engineering & Leakage Prevention
- **6-Table Schema:** Enriched `45,593` orders across 8 Indian metro cities (`BLR`, `MUM`, `DEL`, `HYD`, `PUN`, `CHN`, `KOL`, `JAI`) joined with `restaurants`, `prep_logs`, `rider_pings`, `tickets`, and 18 parsed SOP `policy_clauses`.
- **Anti-Leakage Controls:** Strict chronological `70% / 15% / 15%` split; trailing `30min` restaurant kitchen load and `60min` zone density computed with `closed='left'`; customer 30-day claim counts and rider speeds joined via backward `pd.merge_asof(..., allow_exact_matches=False)`; scalers, vocabularies, and TF-IDF/SVD note embeddings fitted strictly on training data. Memory footprint reduced by **55.74%** (`15.48 MB -> 6.85 MB`).

## 3. Model Architecture, Calibration & Hybrid Policy RAG
- **OrderPulseNet:** Multi-task PyTorch architecture combining entity embeddings (`restaurant_id`, `zone_id`, `rider_id`, `city`, `weather`, `traffic_density`, `vehicle_type`), standardized dense features, and 32-dim kitchen-note embeddings through LayerNorm + SiLU + Dropout residual blocks (`SmoothL1Loss` + `BCEWithLogitsLoss`).
- **Calibration & Hybrid RAG:** Post-hoc L-BFGS Temperature Scaling calibrates breach probabilities (`reports/figures/calibration_curve.png`). `HybridRetriever` blends L2-normalized FAISS dense search with BM25 lexical scoring over 18 SOP clauses (`reports/rag_eval.json`).

## 4. Autonomous Agent & Deterministic Guardrails
- **Workflow:** `Sense -> Retrieve -> Reason -> Guard -> Act` loop supporting English and Hinglish customer messages with `asyncio.wait_for(..., timeout=2.5s)` fallback.
- **Safety:** `InjectionGuard` blocks 100% of adversarial prompt injections (`ESC-8.2`); `RefundCeilingGuard` enforces `₹150` (standard), `₹250` (Gold), `50%` order-value caps, repeat-claim fraud escalation (`FRAUD-3.1`), and high-value order escalation (`ESC-8.1`) with zero ceiling violations (`reports/agent_eval.json`).
