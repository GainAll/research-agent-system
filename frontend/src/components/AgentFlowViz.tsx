/**
 * AgentFlowViz -- Agent 节点流程可视化
 *
 * 用 SVG 渲染 Agent 状态图，根据 node_trace + currentNode 实时标记节点状态：
 *   已完成（绿） / 当前执行中（蓝脉动） / 未执行（灰） / 失败（红）
 * currentNode 由后端 GET /runs/{id} 的 current_node 字段驱动，前端 2s 轮询。
 */

import { useMemo } from "react";
import { AppMessages } from "../i18n";

type NodeStatus = "idle" | "active" | "done" | "fail";
type NodeId =
  | "retrieve"
  | "generate"
  | "review"
  | "citation_validator"
  | "external_reviewer"
  | "human_review";

const NODES = [
  { id: "retrieve", x: 150, y: 30 },
  { id: "generate", x: 150, y: 90 },
  { id: "review", x: 150, y: 150 },
  { id: "citation_validator", x: 150, y: 210 },
  { id: "external_reviewer", x: 150, y: 270 },
  { id: "human_review", x: 150, y: 330 },
] as const;

const EDGES: { from: string; to: string; dashed?: boolean }[] = [
  { from: "retrieve", to: "generate" },
  { from: "generate", to: "review" },
  { from: "review", to: "citation_validator" },
  { from: "citation_validator", to: "external_reviewer" },
  { from: "external_reviewer", to: "human_review" },
  // revision loop 虚线
  { from: "review", to: "generate", dashed: true },
  { from: "citation_validator", to: "generate", dashed: true },
  { from: "external_reviewer", to: "generate", dashed: true },
  { from: "human_review", to: "generate", dashed: true },
];

const NODE_W = 120;
const NODE_H = 36;

function parseTrace(
  trace: string[],
  currentNode: string
): Map<string, NodeStatus> {
  const status = new Map<string, NodeStatus>();
  NODES.forEach((n) => status.set(n.id, "idle"));

  for (const item of trace) {
    const [nodeId, result] = item.split(":");
    if (!status.has(nodeId)) continue;

    if (result === "fail") {
      status.set(nodeId, "fail");
    } else {
      status.set(nodeId, "done");
    }
  }

  // currentNode 来自后端实时追踪——正在执行的节点标为 active（蓝色脉动）
  if (currentNode && status.has(currentNode)) {
    status.set(currentNode, "active");
  }

  return status;
}

const COLOR: Record<NodeStatus, string> = {
  idle: "#d1d5db",
  active: "#3b82f6",
  done: "#10b981",
  fail: "#ef4444",
};

const BG: Record<NodeStatus, string> = {
  idle: "#f9fafb",
  active: "#eff6ff",
  done: "#ecfdf5",
  fail: "#fef2f2",
};

export function AgentFlowViz({
  trace,
  currentNode = "",
  labels,
}: {
  trace: string[];
  currentNode?: string;
  labels: AppMessages["agentFlow"]["nodes"];
}) {
  const statusMap = useMemo(
    () => parseTrace(trace, currentNode),
    [trace, currentNode]
  );

  const nodeMap = Object.fromEntries(NODES.map((n) => [n.id, n]));

  return (
    <svg viewBox="0 0 300 380" className="agent-flow-svg">
      <defs>
        <marker
          id="arrow"
          viewBox="0 0 10 10"
          refX="10"
          refY="5"
          markerWidth="6"
          markerHeight="6"
          orient="auto-start-reverse"
        >
          <path d="M 0 0 L 10 5 L 0 10 z" fill="#9ca3af" />
        </marker>
        <marker
          id="arrow-dashed"
          viewBox="0 0 10 10"
          refX="10"
          refY="5"
          markerWidth="6"
          markerHeight="6"
          orient="auto-start-reverse"
        >
          <path d="M 0 0 L 10 5 L 0 10 z" fill="#d97706" />
        </marker>
      </defs>

      {EDGES.map((edge, i) => {
        const from = nodeMap[edge.from];
        const to = nodeMap[edge.to];
        if (!from || !to) return null;

        const isDashed = edge.dashed;
        if (isDashed) {
          const startX = from.x - NODE_W / 2;
          const startY = from.y + NODE_H / 2;
          const endX = to.x - NODE_W / 2;
          const endY = to.y;
          const midX = Math.min(startX, endX) - 30;
          return (
            <path
              key={i}
              d={`M ${startX} ${startY} C ${midX} ${startY}, ${midX} ${endY}, ${endX} ${endY}`}
              fill="none"
              stroke="#d97706"
              strokeWidth="1.5"
              strokeDasharray="4 3"
              markerEnd="url(#arrow-dashed)"
              opacity="0.6"
            />
          );
        }

        return (
          <line
            key={i}
            x1={from.x}
            y1={from.y + NODE_H / 2}
            x2={to.x}
            y2={to.y - NODE_H / 2}
            stroke="#9ca3af"
            strokeWidth="1.5"
            markerEnd="url(#arrow)"
          />
        );
      })}

      {NODES.map((node) => {
        const st = statusMap.get(node.id) || "idle";
        return (
          <g key={node.id}>
            <rect
              x={node.x - NODE_W / 2}
              y={node.y - NODE_H / 2}
              width={NODE_W}
              height={NODE_H}
              rx="8"
              fill={BG[st]}
              stroke={COLOR[st]}
              strokeWidth={st === "active" ? "2.5" : "2"}
              strokeDasharray={st === "idle" ? "4 3" : "none"}
              className={st === "active" ? "agent-node-pulse" : ""}
            />
            {st === "done" && (
              <text
                x={node.x + NODE_W / 2 - 14}
                y={node.y + 1}
                textAnchor="middle"
                dominantBaseline="central"
                fontSize="12"
                fill={COLOR.done}
              >
                ✓
              </text>
            )}
            {st === "fail" && (
              <text
                x={node.x + NODE_W / 2 - 14}
                y={node.y + 1}
                textAnchor="middle"
                dominantBaseline="central"
                fontSize="12"
                fill={COLOR.fail}
              >
                ✗
              </text>
            )}
            <text
              x={node.x - (st === "done" || st === "fail" ? 4 : 0)}
              y={node.y + 1}
              textAnchor="middle"
              dominantBaseline="central"
              fontSize="11"
              fontWeight="600"
              fill={COLOR[st]}
            >
              {labels[node.id as NodeId]}
            </text>
          </g>
        );
      })}
    </svg>
  );
}
