"""
agents -- LangGraph 多 Agent 编排层

职责：StateGraph 状态机定义、节点实现、条件路由、human-in-the-loop。
设计意图：每个 Agent 节点只做一件事，通过 State 传递数据，不直接调用彼此。
"""
