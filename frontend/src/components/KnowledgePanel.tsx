/**
 * KnowledgePanel -- 知识库状态面板
 *
 * 知识库下拉选择器 + 质量统计卡片（章节分布/密度评分）+ 文档列表 + 删除按钮。
 * collections 来自 GET /knowledge/collections，stats 来自 GET /knowledge/{collection}/stats。
 */

import { useState } from "react";
import { Database, Plus, Trash2 } from "lucide-react";
import { CollectionInfo, CollectionStats, KnowledgeDocument } from "../api";
import { AppMessages } from "../i18n";
import { SECTION_COLORS, sectionLabel } from "../sectionMeta";

function densityTier(avgDensity: number): "low" | "mid" | "high" {
  if (avgDensity >= 4) return "high";
  if (avgDensity >= 2.5) return "mid";
  return "low";
}

export function KnowledgePanel({
  totalChunks,
  documents,
  stats,
  collections,
  selectedCollection,
  onSelectCollection,
  onDeleteDocument,
  text,
}: {
  totalChunks: number;
  documents: KnowledgeDocument[];
  stats: CollectionStats | null;
  collections: CollectionInfo[];
  selectedCollection: string;
  onSelectCollection: (name: string) => void;
  onDeleteDocument: (source: string) => void;
  text: AppMessages["knowledge"];
}) {
  const [isCreating, setIsCreating] = useState(false);
  const [newName, setNewName] = useState("");

  const densityBySource = new Map(
    (stats?.avg_density_per_doc ?? []).map((d) => [d.source, d.avg_density])
  );

  const sectionEntries = Object.entries(stats?.section_distribution ?? {}).filter(
    ([, count]) => count > 0
  );
  const sectionTotal = sectionEntries.reduce((sum, [, count]) => sum + count, 0);

  // density_distribution 的 key 是字符串分数（"unknown" 表示没打分），
  // 整体平均密度按 chunk 数加权——比对每篇文档的平均分再取平均更准确
  const scoredDensityEntries = Object.entries(stats?.density_distribution ?? {}).filter(
    ([key]) => key !== "unknown"
  );
  const scoredChunkCount = scoredDensityEntries.reduce((sum, [, count]) => sum + count, 0);
  const overallAvgDensity =
    scoredChunkCount > 0
      ? scoredDensityEntries.reduce((sum, [score, count]) => sum + Number(score) * count, 0) /
        scoredChunkCount
      : null;

  return (
    <div className="knowledge-panel">
      <div className="sidebar-section-title">
        <Database size={13} />
        {text.title}
      </div>

      <div className="kb-collection-row">
        <select
          className="kb-collection-select"
          value={selectedCollection}
          onChange={(e) => onSelectCollection(e.target.value)}
        >
          {/* selectedCollection 不在已有列表（新建未入库的库）时，显示占位 option */}
          {!collections.find((c) => c.name === selectedCollection) && (
            <option value={selectedCollection}>{selectedCollection} (新)</option>
          )}
          {collections.map((col) => (
            <option key={col.name} value={col.name}>
              {col.name} ({col.count})
            </option>
          ))}
        </select>
        {!isCreating ? (
          <button
            type="button"
            className="kb-new-btn"
            onClick={() => {
              setIsCreating(true);
              setNewName("");
            }}
          >
            <Plus size={13} />
            {text.newCollection}
          </button>
        ) : (
          <span className="kb-new-row">
            <input
              className="kb-new-input"
              value={newName}
              autoFocus
              placeholder={text.newCollectionPlaceholder}
              onChange={(e) => setNewName(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && newName.trim()) {
                  onSelectCollection(newName.trim());
                  setIsCreating(false);
                } else if (e.key === "Escape") {
                  setIsCreating(false);
                }
              }}
            />
            <button
              type="button"
              className="kb-new-confirm"
              onClick={() => {
                if (newName.trim()) {
                  onSelectCollection(newName.trim());
                  setIsCreating(false);
                }
              }}
            >
              ✓
            </button>
            <button type="button" className="kb-new-cancel" onClick={() => setIsCreating(false)}>
              ✕
            </button>
          </span>
        )}
      </div>

      <div className="kb-summary">
        {text.summary(totalChunks, documents.length)}
      </div>

      {documents.length > 0 && (
        <div className="kb-quality-card">
          <div className="kb-quality-row">
            <span>{text.avgDensity}</span>
            {overallAvgDensity !== null ? (
              <strong className={`kb-density-badge kb-density-${densityTier(overallAvgDensity)}`}>
                {overallAvgDensity.toFixed(1)}
              </strong>
            ) : (
              <span className="hint-text">{text.noDensityData}</span>
            )}
          </div>

          <div className="kb-quality-subtitle">{text.sectionDistribution}</div>
          {sectionTotal > 0 ? (
            <>
              <div className="kb-section-bar">
                {sectionEntries.map(([section, count]) => (
                  <span
                    key={section}
                    className="kb-section-segment"
                    style={{
                      width: `${(count / sectionTotal) * 100}%`,
                      background: SECTION_COLORS[section] ?? SECTION_COLORS.unknown,
                    }}
                    title={`${sectionLabel(section, text)}: ${count}`}
                  />
                ))}
              </div>
              <div className="kb-section-legend">
                {sectionEntries
                  .slice()
                  .sort((a, b) => b[1] - a[1])
                  .slice(0, 4)
                  .map(([section, count]) => (
                    <span className="kb-section-legend-item" key={section}>
                      <span
                        className="kb-section-dot"
                        style={{ background: SECTION_COLORS[section] ?? SECTION_COLORS.unknown }}
                      />
                      {sectionLabel(section, text)} {count}
                    </span>
                  ))}
              </div>
            </>
          ) : (
            <div className="hint-text">{text.noSectionData}</div>
          )}
        </div>
      )}

      {documents.length === 0 ? (
        <div className="empty-sidebar">{text.empty}</div>
      ) : (
        <div className="kb-doc-list">
          {documents.map((doc) => {
            const avgDensity = densityBySource.get(doc.source);
            return (
              <div className="kb-doc-item" key={doc.source}>
                <div className="kb-doc-info">
                  <span className="kb-doc-name" title={doc.source}>
                    {doc.source}
                  </span>
                  <small>
                    {text.docStats(doc.chunks, doc.pages)}
                    {(doc.origin || doc.paper_category) && (
                      <span className="kb-doc-meta">
                        {doc.origin || "unknown"}
                        {doc.paper_category ? ` · ${doc.paper_category}` : ""}
                      </span>
                    )}
                    {avgDensity !== undefined && (
                      <span
                        className={`kb-density-badge kb-density-badge-inline kb-density-${densityTier(avgDensity)}`}
                      >
                        {avgDensity.toFixed(1)}
                      </span>
                    )}
                  </small>
                </div>
                <button
                  className="kb-doc-delete"
                  onClick={() => onDeleteDocument(doc.source)}
                  title={text.delete}
                  aria-label={text.delete}
                >
                  <Trash2 size={12} />
                </button>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
