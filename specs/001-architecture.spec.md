# Spec 001: EdgeVision FDE Copilot — Edge-Cloud AIoT Quantization & LangGraph HITL OTA

## 1. Context
Upgrades the RK3588 / Jetson Orin Nano industrial CV deployment experience (`8.5 ms` 10-stream inference, `0.41 → 0.81` IR night-vision recovery) into a modern **LangGraph 5-node HITL OTA + Edge-Cloud Routing + Read-Only NL2SQL** FDE control plane.

## 2. API Contracts
- `POST /api/ablation/simulate` → dynamic L1 pruning / IR calibration / mixed-FP16 simulation.
- `POST /api/agent/diagnose/propose|decide` → 5-node LangGraph `SqliteSaver` + `interrupt()` OTA gate.
- `POST /api/query` & `POST /api/nl2sql` → Runbook RAG + Read-Only Fleet NL2SQL with Prompt Injection defense.
- `GET /api/eval` → `5/5` FDE SLA benchmark.
