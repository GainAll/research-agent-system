import { AppMessages } from "./i18n";

// 章节是结构性标签，不是用户可见文案的一部分，固定调色板即可--
// KnowledgePanel 的章节分布图用这套配色
// （模块处置决策的权威来源是 specs/ 与后端 /modules/dispositions，前端不再镜像）
export const SECTION_COLORS: Record<string, string> = {
  abstract: "#8a8f98",
  introduction: "#5b8def",
  related_work: "#9b6bd6",
  background: "#4fa1a1",
  method: "#1f9e6d",
  experiment: "#d68f1f",
  discussion: "#c45fa0",
  conclusion: "#d65b5b",
  references: "#b5b0a4",
  unknown: "#cfcabd",
};

export function sectionLabel(section: string, text: AppMessages["knowledge"]): string {
  return (text.sections as Record<string, string>)[section] ?? section;
}
