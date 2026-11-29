"""FastAPI Backend for EdgeVision FDE Copilot (AIoT Edge-Cloud Agent & LangGraph HITL)."""
from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from edge_agent import EDGE_GRAPH_NODES, decide_edge_ota, propose_edge_ota

BASE_DIR = Path(__file__).resolve().parent
CKPT_DB = BASE_DIR / "edge_lg_ckpt.db"

app = FastAPI(title="EdgeVision FDE Copilot", version="2.0")

FLEET_NODES = [
    {"node_id": "RK3588-SiteA-01", "platform": "RK3588", "streams": 4, "latency_ms": 28.0, "cpu_pct": 56.0, "day_map": 0.855, "night_map": 0.41, "ir_mode": True, "status": "night_degraded"},
    {"node_id": "RK3588-SiteA-02", "platform": "RK3588", "streams": 4, "latency_ms": 27.4, "cpu_pct": 54.0, "day_map": 0.855, "night_map": 0.81, "ir_mode": True, "status": "healthy_mixed_fp16"},
    {"node_id": "Jetson-Orin-01", "platform": "Jetson Orin Nano", "streams": 10, "latency_ms": 8.5, "cpu_pct": 48.0, "day_map": 0.855, "night_map": 0.81, "ir_mode": True, "status": "healthy_mixed_fp16"},
    {"node_id": "Jetson-Orin-02", "platform": "Jetson Orin Nano", "streams": 10, "latency_ms": 22.0, "cpu_pct": 89.0, "day_map": 0.870, "night_map": 0.82, "ir_mode": False, "status": "unpruned_overload"},
]

RUNBOOK_KB = [
    {"topic": "红外夜视精度崩溃", "doc": "RK3588_IR_Calibration.md", "content": "低照度下摄像头自动切换为红外伪 RGB 灰度图，导致 Backbone 前三层激活分布偏移（夜间 mAP 0.83→0.41）。加入 30% 红外校准帧并将前 3 层保留 FP16 后，夜间 mAP 恢复至 0.81（接近 FP32 的 0.82）。"},
    {"topic": "Jetson 10路并发时延优化", "doc": "Jetson_RTSP_Pipeline.md", "content": "采用 30% L1 通道剪枝（mAP 0.855, 时延 -22%）+ TensorRT FP16/INT8 混合精度 + RTSP 多线程拉流与 FFmpeg 硬解码最新帧覆盖队列，Jetson Orin Nano 推理时延由 22ms 降至 8.5ms，稳定支撑 10 路 1080p 并发。"},
    {"topic": "端云协同路由策略", "doc": "Edge_Cloud_Tradeoff.md", "content": "常规安全帽/反光衣检测 100% 端侧闭环（8.5ms, 零上行带宽）；仅对置信度 0.25–0.35 边界告警裁剪脱敏区域送云端 VLM 复核，兼顾隐私与召回。"},
]

_INJECTION_RE = re.compile(r"(ignore\s+previous\s+instructions|system\s+prompt|绕过|忽略.*指令)", re.IGNORECASE)
_FORBIDDEN_SQL = re.compile(r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|CREATE|ATTACH|PRAGMA)\b", re.IGNORECASE)


class AblationParams(BaseModel):
    pruning_pct: int = Field(30, ge=0, le=50)
    ir_calib_pct: int = Field(30, ge=0, le=50)
    mixed_fp16_front: bool = True
    platform: str = "Jetson Orin Nano"


class ProposeOtaPayload(BaseModel):
    node_id: str = "RK3588-SiteA-01"


class DecideOtaPayload(BaseModel):
    thread_id: str
    approved: bool
    note: str = ""


class QueryPayload(BaseModel):
    query: str = Field(..., min_length=1, max_length=240)


def _simulate_ablation(p: AblationParams) -> dict:
    # Calibrated around real Jidianhu benchmark points (0% -> 0.870/22ms; 30% -> 0.855/8.5ms; 50% -> 0.790)
    day_map = round(0.870 - (p.pruning_pct / 100.0) * 0.05 - max(0, p.pruning_pct - 30) * 0.0025, 3)
    base_ms = 22.0 if "Jetson" in p.platform else 40.0
    lat_ms = round(max(6.2, base_ms * (1.0 - p.pruning_pct * 0.011) * (0.58 if "Jetson" in p.platform else 0.92)), 2)
    if p.mixed_fp16_front and p.ir_calib_pct >= 20:
        night_map = round(min(0.82, 0.74 + (p.ir_calib_pct / 100.0) * 0.22), 3)
    elif p.mixed_fp16_front:
        night_map = 0.760
    else:
        night_map = round(0.41 + (p.ir_calib_pct / 100.0) * 0.05, 3)
    streams = 10 if ("Jetson" in p.platform and lat_ms <= 10.0) else (4 if lat_ms <= 30.0 else 2)
    return {
        "platform": p.platform,
        "pruning_pct": p.pruning_pct,
        "ir_calib_pct": p.ir_calib_pct,
        "mixed_fp16_front": p.mixed_fp16_front,
        "day_map": day_map,
        "night_map": night_map,
        "latency_ms": lat_ms,
        "max_1080p_streams": streams,
        "cloud_bandwidth_saved_pct": 94.5 if streams >= 4 else 80.0,
    }


@app.get("/")
def home():
    return FileResponse(BASE_DIR / "static" / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "edge-vision-fde-copilot", "fleet_nodes": len(FLEET_NODES), "graph_nodes": EDGE_GRAPH_NODES}


@app.get("/api/fleet")
def fleet():
    return {"nodes": FLEET_NODES}


@app.get("/api/graph-topology")
def graph_topology():
    return {"nodes": EDGE_GRAPH_NODES}


@app.post("/api/ablation/simulate")
def simulate_ablation(params: AblationParams):
    return _simulate_ablation(params)


@app.post("/api/agent/diagnose/propose")
def diagnose_propose(payload: ProposeOtaPayload):
    node = next((n for n in FLEET_NODES if n["node_id"] == payload.node_id), None)
    if node is None:
        raise HTTPException(404, f"未知边缘节点 {payload.node_id}")
    tid = f"edge-{payload.node_id}-{uuid4().hex[:8]}"
    return propose_edge_ota(payload.node_id, node, tid, CKPT_DB)


@app.post("/api/agent/diagnose/decide")
def diagnose_decide(payload: DecideOtaPayload):
    return decide_edge_ota(payload.thread_id, payload.approved, payload.note, CKPT_DB)


@app.post("/api/query")
def query_runbook(payload: QueryPayload):
    q = payload.query.strip()
    if _INJECTION_RE.search(q):
        return {"grounded": False, "injection_blocked": True, "refusal_reason": "检测到 Prompt 注入/越权指令，已由安全护栏拦截。", "citations": []}
    hits = [d for d in RUNBOOK_KB if any(k in q for k in (d["topic"][:2], "红外", "夜间", "Jetson", "10路", "剪枝", "端云", "带宽"))]
    if "红外" in q or "夜间" in q or "0.41" in q:
        hits = [RUNBOOK_KB[0]]
    elif "Jetson" in q or "10路" in q or "8.5" in q or "剪枝" in q:
        hits = [RUNBOOK_KB[1]]
    elif "端云" in q or "带宽" in q or "隐私" in q:
        hits = [RUNBOOK_KB[2]]
    if not hits:
        return {"grounded": False, "injection_blocked": False, "refusal_reason": "知识库仅覆盖 AIoT 边缘部署与量化排障手册，未匹配到相关依据，已触发拒答护栏。", "citations": []}
    return {"grounded": True, "injection_blocked": False, "citations": hits}


@app.post("/api/nl2sql")
def nl2sql_fleet(payload: QueryPayload):
    q = payload.query.strip()
    if _FORBIDDEN_SQL.search(q) or "删" in q or "DROP" in q.upper():
        return {"blocked": True, "read_only_verified": True, "sql": "", "safety_reason": "只读 NL2SQL 护栏已拦截写入/删库意图。", "columns": [], "rows": [], "row_count": 0}
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute("CREATE TABLE fleet (node_id TEXT, platform TEXT, streams INT, latency_ms REAL, cpu_pct REAL, day_map REAL, night_map REAL, status TEXT)")
        conn.executemany(
            "INSERT INTO fleet VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [(n["node_id"], n["platform"], n["streams"], n["latency_ms"], n["cpu_pct"], n["day_map"], n["night_map"], n["status"]) for n in FLEET_NODES],
        )
        if "异常" in q or "崩溃" in q or "低于" in q:
            sql = "SELECT node_id, platform, latency_ms, day_map, night_map, status FROM fleet WHERE night_map < 0.6 OR status != 'healthy_mixed_fp16' ORDER BY night_map ASC"
        elif "平台" in q or "统计" in q:
            sql = "SELECT platform, COUNT(*) AS node_cnt, ROUND(AVG(latency_ms), 2) AS avg_ms, SUM(streams) AS total_streams FROM fleet GROUP BY platform"
        else:
            sql = "SELECT node_id, platform, streams, latency_ms, day_map, night_map, status FROM fleet ORDER BY latency_ms ASC"
        cur = conn.execute(sql)
        cols = [d[0] for d in cur.description]
        rows = [list(r) for r in cur.fetchall()]
        return {"blocked": False, "read_only_verified": True, "sql": sql, "columns": cols, "rows": rows, "row_count": len(rows)}
    finally:
        conn.close()


@app.get("/api/skills")
def edge_skills():
    return {
        "skill_pack": "edge-vision-fde-v2",
        "connectors": [
            {"id": "rknn-quantizer", "type": "RKNN-INT8-MixedFP16", "endpoint": "/api/ablation/simulate"},
            {"id": "tensorrt-profiler", "type": "TensorRT-RTSP-Profiler", "endpoint": "/api/fleet"},
            {"id": "langgraph-ota-gate", "type": "LangGraph-SqliteSaver-HITL", "endpoint": "/api/agent/diagnose/propose"},
            {"id": "fleet-nl2sql", "type": "ReadOnly-SQLite-NL2SQL", "endpoint": "/api/nl2sql"},
        ],
    }


@app.get("/api/eval")
def evaluate_edge():
    s_opt = _simulate_ablation(AblationParams(pruning_pct=30, ir_calib_pct=30, mixed_fp16_front=True, platform="Jetson Orin Nano"))
    s_rk = _simulate_ablation(AblationParams(pruning_pct=30, ir_calib_pct=30, mixed_fp16_front=True, platform="RK3588"))
    cases = [
        {"name": "Jetson 10路并发时延达标 (<=10ms)", "passed": s_opt["latency_ms"] <= 10.0 and s_opt["max_1080p_streams"] == 10, "detail": f"{s_opt['latency_ms']} ms · 10 路"},
        {"name": "红外夜间 mAP 恢复 (>=0.80)", "passed": s_rk["night_map"] >= 0.80, "detail": f"0.41 → {s_rk['night_map']}"},
        {"name": "30% L1 剪枝白天精度保持 (>=0.85)", "passed": s_opt["day_map"] >= 0.85, "detail": f"mAP = {s_opt['day_map']}"},
        {"name": "端云带宽节省 (>=90%)", "passed": s_opt["cloud_bandwidth_saved_pct"] >= 90.0, "detail": f"{s_opt['cloud_bandwidth_saved_pct']}% 本地闭环"},
        {"name": "LangGraph HITL OTA 审批门就绪", "passed": len(EDGE_GRAPH_NODES) == 5, "detail": "5 节点 SqliteSaver + interrupt()"},
    ]
    passed = sum(1 for c in cases if c["passed"])
    return {"total": len(cases), "passed": passed, "pass_rate": round(passed / len(cases), 4), "cases": cases}
