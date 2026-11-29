# FDE 企业私有化部署与运维手册 (Deployment & Ops Runbook)

## 1. 容器化与 Kubernetes 部署
```bash
docker build -t edge-vision-fde-copilot:latest .
kubectl apply -f k8s/deployment.yaml
```

## 2. 健康检查与回归门禁
- `GET /api/health`、`GET /api/eval`（5/5 通过）、`GET /api/skills`（FDE 连接器清单）。
- `python -m pytest test_edge.py -q`（3 passed）。
