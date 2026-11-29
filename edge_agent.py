"""LangGraph 5-Node Edge-Cloud FDE Diagnostic & HITL OTA Rollout Agent."""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

EDGE_GRAPH_NODES = [
    {"id": "telemetry_ingest", "label": "1. 端侧遥测接入", "desc": "RTSP & NPU Telemetry"},
    {"id": "ablation_diagnose", "label": "2. 四步消融定位", "desc": "IR Shift & Layer Audit"},
    {"id": "edge_cloud_router", "label": "3. 端云协同权衡", "desc": "Cost / Latency / Privacy"},
    {"id": "hitl_ota_gate", "label": "4. 人工 OTA 审批门", "desc": "HITL Interrupt Gate"},
    {"id": "ota_canary_verify", "label": "5. 灰度发布验收", "desc": "Canary Rollout / Rollback"},
]


class EdgeDiagnosticState(TypedDict, total=False):
    node_id: str
    telemetry: dict[str, Any]
    ablation_steps: list[dict[str, Any]]
    routing_decision: dict[str, Any]
    trace: list[str]
    approved: bool
    operator_note: str
    rollout_report: dict[str, Any]


def telemetry_ingest(state: EdgeDiagnosticState) -> dict[str, Any]:
    return {"trace": [*state.get("trace", []), "telemetry_ingest"]}


def ablation_diagnose(state: EdgeDiagnosticState) -> dict[str, Any]:
    tel = state["telemetry"]
    is_ir_fault = tel.get("night_map", 0.81) < 0.55
    steps = [
        {"step": "EXP-01", "action": "普通夜间校准样本翻倍 (20%→40%)", "night_map": 0.43, "verdict": "证伪：非样本数量问题"},
        {"step": "EXP-02", "action": "原模型 FP32 夜间推理基线", "night_map": 0.82, "verdict": "确认：量化引入精度崩溃"},
        {"step": "EXP-03", "action": "Backbone 前三层切回 FP16", "night_map": 0.76, "verdict": "锁定：首端伪RGB激活偏移"},
        {"step": "ROOT-04", "action": "30% 红外校准集 + 前三层 FP16", "night_map": 0.81, "verdict": "闭环：近 FP32 (0.82) 上限"},
    ] if is_ir_fault else [
        {"step": "CHECK-01", "action": "30% L1 通道剪枝 + 混合精度巡检", "night_map": tel.get("night_map", 0.81), "verdict": "健康：满足端侧 SLA"},
    ]
    return {
        "ablation_steps": steps,
        "trace": [*state.get("trace", []), "ablation_diagnose"],
    }


def edge_cloud_router(state: EdgeDiagnosticState) -> dict[str, Any]:
    tel = state["telemetry"]
    platform = tel.get("platform", "Jetson Orin Nano")
    edge_ms = 8.5 if "Jetson" in platform else 28.0
    decision = {
        "recommended_mode": "Edge INT8 + First-3-Layers FP16 (Cloud VLM Fallback for conf < 0.35)",
        "edge_latency_ms": edge_ms,
        "cloud_vlm_latency_ms": 420.0,
        "monthly_bandwidth_saved_gb": 1840 if "Jetson" in platform else 740,
        "privacy_boundary": "100% 本地闭环推理，仅低置信度脱敏裁剪框异步复核",
    }
    return {
        "routing_decision": decision,
        "trace": [*state.get("trace", []), "edge_cloud_router"],
    }


def hitl_ota_gate(state: EdgeDiagnosticState) -> dict[str, Any]:
    res = interrupt(
        {
            "type": "edge_ota_hitl",
            "node_id": state["node_id"],
            "ablation_steps": state.get("ablation_steps", []),
            "routing_decision": state.get("routing_decision", {}),
        }
    )
    approved = bool(res.get("approved", True)) if isinstance(res, dict) else True
    note = str(res.get("note", "")) if isinstance(res, dict) else ""
    return {
        "approved": approved,
        "operator_note": note,
        "trace": [*state.get("trace", []), "hitl_ota_gate"],
    }


def ota_canary_verify(state: EdgeDiagnosticState) -> dict[str, Any]:
    approved = state.get("approved", False)
    tel = state["telemetry"]
    report = {
        "rollout_id": f"OTA-{state['node_id']}",
        "node_id": state["node_id"],
        "status": "promoted_canary" if approved else "rejected_keep_baseline",
        "status_label": "已批准灰度下发 (30% 剪枝 + 红外混合精度)" if approved else "已拒绝下发 · 保持当前稳定基线",
        "before_night_map": tel.get("night_map", 0.41),
        "after_night_map": 0.81 if approved else tel.get("night_map", 0.41),
        "edge_latency_ms": state.get("routing_decision", {}).get("edge_latency_ms", 8.5),
        "operator_note": state.get("operator_note", ""),
        "routing_decision": state.get("routing_decision", {}),
    }
    return {
        "rollout_report": report,
        "trace": [*state.get("trace", []), "ota_canary_verify"],
    }


def build_edge_graph(checkpointer: SqliteSaver):
    builder = StateGraph(EdgeDiagnosticState)
    builder.add_node("telemetry_ingest", telemetry_ingest)
    builder.add_node("ablation_diagnose", ablation_diagnose)
    builder.add_node("edge_cloud_router", edge_cloud_router)
    builder.add_node("hitl_ota_gate", hitl_ota_gate)
    builder.add_node("ota_canary_verify", ota_canary_verify)

    builder.add_edge(START, "telemetry_ingest")
    builder.add_edge("telemetry_ingest", "ablation_diagnose")
    builder.add_edge("ablation_diagnose", "edge_cloud_router")
    builder.add_edge("edge_cloud_router", "hitl_ota_gate")
    builder.add_edge("hitl_ota_gate", "ota_canary_verify")
    builder.add_edge("ota_canary_verify", END)
    return builder.compile(checkpointer=checkpointer)


def propose_edge_ota(node_id: str, telemetry: dict[str, Any], thread_id: str, db_path: str | Path) -> dict[str, Any]:
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    try:
        graph = build_edge_graph(SqliteSaver(conn))
        out = graph.invoke(
            {"node_id": node_id, "telemetry": telemetry, "trace": []},
            config={"configurable": {"thread_id": thread_id}},
        )
        intr = out["__interrupt__"][0]
        return {
            "status": "awaiting_ota_approval",
            "thread_id": thread_id,
            "trace": out.get("trace", []),
            "proposal": getattr(intr, "value", intr),
        }
    finally:
        conn.close()


def decide_edge_ota(thread_id: str, approved: bool, note: str, db_path: str | Path) -> dict[str, Any]:
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    try:
        graph = build_edge_graph(SqliteSaver(conn))
        out = graph.invoke(
            Command(resume={"approved": approved, "note": note}),
            config={"configurable": {"thread_id": thread_id}},
        )
        return {
            "status": "completed",
            "thread_id": thread_id,
            "trace": out.get("trace", []),
            "rollout_report": out["rollout_report"],
        }
    finally:
        conn.close()
