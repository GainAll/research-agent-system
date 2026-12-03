"""
api -- FastAPI 服务层

职责：HTTP 端点定义、请求校验、Agent 运行容器（Harness）。
设计意图：API 层管理 Agent 生命周期，把 LangGraph 的 interrupt/resume 转成 HTTP 语义。
"""
