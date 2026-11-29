# EdgeVision FDE Copilot

**AIoT 端云协同智能体与 LangGraph HITL OTA 治理台**

> 将 RK3588 / Jetson Orin Nano 工地安全检测模型剪枝量化、红外夜视偏移修复（`0.41 → 0.81`）与 10 路并发部署（`22 ms → 8.5 ms`）实战，升级为符合现代 Agent Infra 与 FDE 交付标准的 **LangGraph 5 节点诊断 + HITL OTA 审批 + 端云路由权衡 + 只读 NL2SQL / Runbook RAG 平台**。

## 界面预览

![EdgeVision FDE Copilot HITL OTA](docs/screenshots/edge-fde-hitl.png)

*图 1：端侧剪枝与红外校准实时仿真 + 边缘集群遥测 + LangGraph 5 节点诊断在 `hitl_ota_gate` 节点挂起审批。*

![EdgeVision FDE Copilot Completed + NL2SQL](docs/screenshots/edge-fde-main.png)

*图 2：人工批准灰度下发后夜间 mAP 恢复至 0.81，并支持集群只读 NL2SQL 查询与部署手册 RAG 溯源。*

## 核心能力与实测指标
- **实测端侧优化基线**：30% L1 通道剪枝（mAP `0.855`、时延 `-22%`）；30% 红外夜视校准 + 前三层保留 FP16 将夜间 mAP 从 `0.41` 恢复至 `0.81`（接近 FP32 的 `0.82`）；Jetson Orin Nano 实现 `8.5 ms` / 10 路 1080p 并发。
- **LangGraph 5 节点 HITL OTA 审批流**（`edge_agent.py`）：`telemetry_ingest → ablation_diagnose → edge_cloud_router → hitl_ota_gate (interrupt) → ota_canary_verify`，挂接 `SqliteSaver` 检查点持久化。
- **端云协同路由权衡**：94.5% 本地闭环推理（零云端出网成本与隐私风险），仅低置信度边界框异步送云端 VLM 复核。
- **企业级安全护栏与交付**：内置 Runbook RAG + 只读 SQLite NL2SQL + Prompt 注入防御 + `Dockerfile` + `k8s/deployment.yaml` + SDD 规范（`specs/`）+ CI。

## 快速运行
```bash
pip install -r requirements.txt
python -m pytest test_edge.py -q
python -m uvicorn server:app --host 127.0.0.1 --port 8015
```
访问 `http://127.0.0.1:8015/`。
