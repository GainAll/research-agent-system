import {
  AlertCircle,
  CheckCircle2,
  CircleDashed,
  ClipboardList,
  Download,
  ExternalLink,
  FileText,
  RefreshCcw,
  RotateCcw,
  Send,
  Sparkles,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import Markdown from "react-markdown";
import {
  API_BASE_URL,
  Citation,
  CollectionInfo,
  CollectionStats,
  HumanReviewPayload,
  KnowledgeDocument,
  ReviewState,
  RunResponse,
  RunStatus,
  SearchDownloadStatus,
  PaperResult,
  SurveyPreset,
  cancelRun,
  createRun,
  deleteDocument,
  exportPdf,
  generateConversationId,
  getCollectionDocuments,
  getCollectionStats,
  getCollections,
  getExportDownloadUrl,
  getFileUrl,
  getRun,
  getSurveyPresets,
  listPersistDirs,
  listRuns,
  resumeRun,
  searchPapers,
  downloadPapers,
} from "./api";
import { AgentFlowViz } from "./components/AgentFlowViz";
import { KnowledgePanel } from "./components/KnowledgePanel";
import { PdfUpload } from "./components/PdfUpload";
import {
  AppMessages,
  LANGUAGE_STORAGE_KEY,
  Language,
  getStoredLanguage,
  messages,
} from "./i18n";

type RunItem = {
  threadId: string;
  title: string;
  status: RunStatus;
  response?: RunResponse;
  error?: string;
  currentNode?: string;
  // D2：同一个 conversation_id 的多轮 run 在侧边栏合并展示为一个对话
  conversationId?: string;
};

type Workflow = "discover" | "survey" | "qa";

const DEFAULT_QUESTION =
  "AI Agent 系统中的工具调用与任务规划";
const POLL_INTERVAL_MS = 2000;

export function App() {
  const [language, setLanguage] = useState<Language>(() => getStoredLanguage());
  const [question, setQuestion] = useState(DEFAULT_QUESTION);
  const [persistDir, setPersistDir] = useState(".chroma");
  const [persistDirs, setPersistDirs] = useState<string[]>([]);
  const [customPersistDir, setCustomPersistDir] = useState(false);
  const [topK, setTopK] = useState(5);
  const [maxRevisions, setMaxRevisions] = useState(2);
  const [alpha, setAlpha] = useState(0.5);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [workflow, setWorkflow] = useState<Workflow>("discover");
  const mode: "qa" | "survey" = workflow === "qa" ? "qa" : "survey";
  const [surveyPresets, setSurveyPresets] = useState<SurveyPreset[]>([]);
  const [selectedPresetId, setSelectedPresetId] = useState("field_survey");
  const [paperQuery, setPaperQuery] = useState(DEFAULT_QUESTION);
  const [paperMode, setPaperMode] = useState<"frontier" | "corpus_3y">("frontier");
  const [paperResults, setPaperResults] = useState<PaperResult[]>([]);
  const [selectedPaperIds, setSelectedPaperIds] = useState<Set<string>>(new Set());
  const [paperSearchStatus, setPaperSearchStatus] = useState<"idle" | "searching" | "downloading" | "error">("idle");
  const [paperWorkflowMessage, setPaperWorkflowMessage] = useState("");
  const [downloadStatuses, setDownloadStatuses] = useState<SearchDownloadStatus[]>([]);
  const [runs, setRuns] = useState<RunItem[]>([]);
  const [selectedThreadId, setSelectedThreadId] = useState<string | null>(null);
  const [activeConversationId, setActiveConversationId] = useState<string | null>(null);
  const [followUpQuestion, setFollowUpQuestion] = useState("");
  const [humanFeedback, setHumanFeedback] = useState("");

  // 知识库状态
  const [kbChunks, setKbChunks] = useState(0);
  const [kbDocs, setKbDocs] = useState<KnowledgeDocument[]>([]);
  const [kbStats, setKbStats] = useState<CollectionStats | null>(null);
  const [collections, setCollections] = useState<CollectionInfo[]>([]);
  const [selectedCollection, setSelectedCollection] = useState("research_chunks");
  // 上一轮已知 collection 名集合：用于区分"被删的库"（需重置回第一个）和"用户新建未入库的库名"（不应重置）
  const prevCollectionNames = useRef<Set<string>>(new Set());

  // PDF 导出状态
  const [exporting, setExporting] = useState(false);
  const [exportUrl, setExportUrl] = useState<string | null>(null);

  // 轮询 ref
  const pollRef = useRef<ReturnType<typeof setInterval> | null>(null);

  const selectedRun = useMemo(
    () => runs.find((run) => run.threadId === selectedThreadId) ?? null,
    [runs, selectedThreadId]
  );

  // D2：按 conversationId 分组——同一组内 runs 顺序与 runs 数组一致（最新的在前）
  const conversationGroups = useMemo(() => {
    const map = new Map<string, RunItem[]>();
    for (const run of runs) {
      if (!run.conversationId) continue;
      const group = map.get(run.conversationId);
      if (group) group.push(run);
      else map.set(run.conversationId, [run]);
    }
    return map;
  }, [runs]);

  // 侧边栏列表：每个对话只出现一次（取该对话最近一次出现的位置），
  // 没有 conversationId 的单轮 run 照旧逐条展示
  const sidebarItems = useMemo(() => {
    const seen = new Set<string>();
    const items: Array<
      { kind: "conversation"; key: string; conversationId: string } | { kind: "run"; key: string; run: RunItem }
    > = [];
    for (const run of runs) {
      if (run.conversationId) {
        if (seen.has(run.conversationId)) continue;
        seen.add(run.conversationId);
        items.push({ kind: "conversation", key: run.conversationId, conversationId: run.conversationId });
      } else {
        items.push({ kind: "run", key: run.threadId, run });
      }
    }
    return items;
  }, [runs]);

  // 对话内逐轮聊天展示需要按时间正序（最早的问题在最上面）
  const activeConversationRuns = useMemo(() => {
    if (!activeConversationId) return [];
    return (conversationGroups.get(activeConversationId) ?? []).slice().reverse();
  }, [activeConversationId, conversationGroups]);

  const latestConversationRun =
    activeConversationRuns.length > 0
      ? activeConversationRuns[activeConversationRuns.length - 1]
      : null;

  // 对话模式下，轮询/刷新/继续追问都作用于该对话最新一轮，而不是 selectedRun
  const effectiveRun = activeConversationId ? latestConversationRun : selectedRun;

  const text = messages[language];

  // ----- 知识库目录下拉列表 -----
  const refreshPersistDirs = useCallback(() => {
    listPersistDirs()
      .then((res) => setPersistDirs(res.persist_dirs))
      .catch(() => {});
  }, []);

  useEffect(() => {
    refreshPersistDirs();
  }, [refreshPersistDirs]);

  useEffect(() => {
    getSurveyPresets()
      .then((res) => {
        setSurveyPresets(res.presets);
        if (res.presets.length > 0) {
          setSelectedPresetId((current) =>
            res.presets.some((preset) => preset.preset_id === current)
              ? current
              : res.presets[0].preset_id
          );
        }
      })
      .catch(() => {});
  }, []);

  // ----- 启动时拉取历史任务列表（持久化在后端 sqlite，刷新/重启都不丢） -----
  useEffect(() => {
    listRuns()
      .then((res) => {
        setRuns(
          res.runs.map((r) => ({
            threadId: r.thread_id,
            title: r.title,
            status: r.status,
            error: r.error ?? undefined,
            conversationId: r.conversation_id ?? undefined,
          }))
        );
      })
      .catch(() => {});
  }, []);

  // ----- 选中一个没有完整内容的历史任务时，按需补拉详情 -----
  useEffect(() => {
    if (!effectiveRun || effectiveRun.response || effectiveRun.status === "thinking") return;
    if (effectiveRun.threadId.startsWith("pending-") || effectiveRun.threadId.startsWith("error-")) return;

    getRun(effectiveRun.threadId)
      .then((response) => {
        addOrUpdateRun(responseToRun(response, effectiveRun.title, effectiveRun.conversationId));
      })
      .catch(() => {});
  }, [effectiveRun?.threadId, effectiveRun?.response]);

  // ----- 知识库刷新 -----
  const refreshKnowledge = useCallback(() => {
    refreshPersistDirs();
    getCollections(persistDir)
      .then((res) => {
        setCollections(res.collections);
        const currentNames = new Set(res.collections.map((c) => c.name));
        // 只在 selectedCollection 之前存在、现在没了（被删）时重置回第一个；
        // 用户新建未入库的库名不在列表里，不应被重置（否则新建库立刻被冲掉）
        if (
          selectedCollection &&
          prevCollectionNames.current.has(selectedCollection) &&
          !currentNames.has(selectedCollection) &&
          res.collections.length > 0
        ) {
          setSelectedCollection(res.collections[0].name);
        }
        prevCollectionNames.current = currentNames;
      })
      .catch(() => {});

    getCollectionDocuments(selectedCollection, persistDir)
      .then((res) => {
        setKbChunks(res.total_chunks);
        setKbDocs(res.documents);
      })
      .catch((err) => console.warn("Knowledge fetch failed:", err));

    getCollectionStats(selectedCollection, persistDir)
      .then(setKbStats)
      .catch((err) => console.warn("Knowledge stats fetch failed:", err));
  }, [persistDir, selectedCollection]);

  useEffect(() => {
    refreshKnowledge();
  }, [refreshKnowledge]);

  useEffect(() => {
    window.localStorage.setItem(LANGUAGE_STORAGE_KEY, language);
  }, [language]);

  // ----- 轮询逻辑：thinking 状态下每 2 秒 GET /runs/{id} -----
  useEffect(() => {
    if (pollRef.current) {
      clearInterval(pollRef.current);
      pollRef.current = null;
    }

    if (!effectiveRun || effectiveRun.status !== "thinking" || effectiveRun.threadId.startsWith("pending-")) {
      return;
    }

    const threadId = effectiveRun.threadId;

    pollRef.current = setInterval(async () => {
      try {
        const response = await getRun(threadId);
        if (response.status === "thinking") {
          // 更新 currentNode 和 node_trace
          setRuns((current) =>
            current.map((r) =>
              r.threadId === threadId
                ? { ...r, currentNode: response.current_node || "", response }
                : r
            )
          );
        } else {
          // 完成或错误——停止轮询
          setRuns((current) =>
            current.map((r) =>
              r.threadId === threadId
                ? responseToRun(response, r.title, r.conversationId)
                : r
            )
          );
          if (pollRef.current) {
            clearInterval(pollRef.current);
            pollRef.current = null;
          }
        }
      } catch {
        // 轮询失败不中断
      }
    }, POLL_INTERVAL_MS);

    return () => {
      if (pollRef.current) {
        clearInterval(pollRef.current);
        pollRef.current = null;
      }
    };
  }, [effectiveRun?.threadId, effectiveRun?.status]);

  // ----- 操作处理 -----
  async function handleStartRun() {
    const title = question.trim() || text.app.untitledRun;
    setExportUrl(null);
    // 顶部主输入框永远代表"开新话题"——只有 qa 模式才需要对话记忆，
    // survey 模式每次都是独立的一次性生成，不接入 D2
    const conversationId = mode === "qa" ? generateConversationId() : undefined;

    try {
      const response = await createRun({
        question: title,
        persist_dir: persistDir,
        top_k: topK,
        max_revisions: maxRevisions,
        mode,
        conversation_id: conversationId,
        alpha,
        preset_id: mode === "survey" ? selectedPresetId : undefined,
      });
      const runItem: RunItem = {
        threadId: response.thread_id,
        title,
        status: "thinking",
        currentNode: "",
        response,
        conversationId,
      };
      addOrUpdateRun(runItem);
      if (conversationId) {
        setActiveConversationId(conversationId);
        setSelectedThreadId(null);
      } else {
        setSelectedThreadId(response.thread_id);
        setActiveConversationId(null);
      }
      setHumanFeedback("");
      setFollowUpQuestion("");
    } catch (error) {
      const localThreadId = `error-${crypto.randomUUID()}`;
      addOrUpdateRun({
        threadId: localThreadId,
        title,
        status: "error",
        error: errorToMessage(error, text),
        conversationId,
      });
      if (conversationId) {
        setActiveConversationId(conversationId);
        setSelectedThreadId(null);
      } else {
        setSelectedThreadId(localThreadId);
        setActiveConversationId(null);
      }
    }
  }

  // ----- 继续追问：复用同一个 conversation_id，后端据此把之前的 Q&A 注入 prompt -----
  async function handleFollowUp() {
    const title = followUpQuestion.trim();
    if (!activeConversationId || !title) return;

    try {
      const response = await createRun({
        question: title,
        persist_dir: persistDir,
        top_k: topK,
        max_revisions: maxRevisions,
        mode: "qa",
        conversation_id: activeConversationId,
        alpha,
      });
      addOrUpdateRun({
        threadId: response.thread_id,
        title,
        status: "thinking",
        currentNode: "",
        response,
        conversationId: activeConversationId,
      });
      setFollowUpQuestion("");
      setHumanFeedback("");
    } catch (error) {
      addOrUpdateRun({
        threadId: `error-${crypto.randomUUID()}`,
        title,
        status: "error",
        error: errorToMessage(error, text),
        conversationId: activeConversationId,
      });
    }
  }

  function handleNewConversation() {
    setActiveConversationId(null);
    setSelectedThreadId(null);
    setFollowUpQuestion("");
    setHumanFeedback("");
  }

  async function handleRefreshRun() {
    if (!effectiveRun || effectiveRun.threadId.startsWith("pending-") || effectiveRun.threadId.startsWith("error-")) return;
    try {
      const response = await getRun(effectiveRun.threadId);
      addOrUpdateRun(responseToRun(response, effectiveRun.title, effectiveRun.conversationId));
    } catch (error) {
      addOrUpdateRun({
        ...effectiveRun,
        status: "error",
        error: errorToMessage(error, text),
      });
    }
  }

  async function handleResume(decision: "accept" | "revise") {
    if (!effectiveRun || effectiveRun.threadId.startsWith("pending-")) return;
    try {
      const response = await resumeRun(effectiveRun.threadId, {
        human_decision: decision,
        human_feedback: decision === "revise" ? humanFeedback : "",
      });
      // resume 也是异步的，返回 thinking 状态
      if (response.status === "thinking") {
        setRuns((current) =>
          current.map((r) =>
            r.threadId === effectiveRun.threadId
              ? { ...r, status: "thinking", currentNode: "" }
              : r
          )
        );
      } else {
        addOrUpdateRun(responseToRun(response, effectiveRun.title, effectiveRun.conversationId));
      }
      setHumanFeedback("");
    } catch (error) {
      addOrUpdateRun({
        ...effectiveRun,
        status: "error",
        error: errorToMessage(error, text),
      });
    }
  }

  async function handleExportPdf() {
    if (!effectiveRun?.response?.answer) return;
    setExporting(true);
    try {
      const result = await exportPdf(
        effectiveRun.response.answer,
        question.slice(0, 40)
      );
      setExportUrl(getExportDownloadUrl(result.download_url));
    } catch (error) {
      console.error("Export failed:", error);
    } finally {
      setExporting(false);
    }
  }

  async function handleDeleteDocument(source: string) {
    if (!confirm(text.knowledge.deleteConfirm(source))) return;
    try {
      await deleteDocument(selectedCollection, source, persistDir);
      refreshKnowledge();
    } catch (error) {
      console.error("Delete failed:", error);
    }
  }

  async function handleSearchPapers() {
    const query = paperQuery.trim() || question.trim();
    if (!query) return;
    setPaperSearchStatus("searching");
    setPaperWorkflowMessage("");
    setDownloadStatuses([]);
    try {
      const response = await searchPapers({
        query,
        mode: paperMode,
        limit: paperMode === "corpus_3y" ? 40 : 15,
      });
      setPaperResults(response.results);
      setSelectedPaperIds(new Set(response.results.slice(0, 5).map(paperKey)));
      setPaperWorkflowMessage(text.paperDiscovery.searchComplete(response.results.length));
    } catch (error) {
      setPaperWorkflowMessage(errorToMessage(error, text));
      setPaperSearchStatus("error");
      return;
    }
    setPaperSearchStatus("idle");
  }

  async function handleDownloadSelectedPapers() {
    const selected = paperResults.filter((paper) => selectedPaperIds.has(paperKey(paper)));
    if (!selected.length) return;
    setPaperSearchStatus("downloading");
    setPaperWorkflowMessage("");
    try {
      const response = await downloadPapers({
        papers: selected,
        persist_dir: persistDir,
        collection_name: selectedCollection,
      });
      setDownloadStatuses(response.results);
      setPaperWorkflowMessage(text.paperDiscovery.downloadComplete(response.results.length));
      refreshKnowledge();
    } catch (error) {
      setPaperWorkflowMessage(errorToMessage(error, text));
      setPaperSearchStatus("error");
      return;
    }
    setPaperSearchStatus("idle");
  }

  function togglePaperSelection(paper: PaperResult) {
    const key = paperKey(paper);
    setSelectedPaperIds((current) => {
      const next = new Set(current);
      if (next.has(key)) next.delete(key);
      else next.add(key);
      return next;
    });
  }

  async function handleCancelRun(threadId: string) {
    try {
      const response = await cancelRun(threadId);
      setRuns((current) =>
        current.map((run) =>
          run.threadId === threadId
            ? responseToRun(response, run.title, run.conversationId)
            : run
        )
      );
    } catch (error) {
      setRuns((current) =>
        current.map((run) =>
          run.threadId === threadId
            ? { ...run, status: "error", error: errorToMessage(error, text) }
            : run
        )
      );
    }
  }

  function addOrUpdateRun(nextRun: RunItem) {
    setRuns((current) => {
      const exists = current.some((r) => r.threadId === nextRun.threadId);
      if (exists)
        return current.map((r) =>
          r.threadId === nextRun.threadId ? nextRun : r
        );
      return [nextRun, ...current];
    });
  }

  return (
    <main className="app-shell">
      {/* ====== Left Sidebar ====== */}
      <aside className="run-sidebar">
        <div className="brand-row">
          <div className="brand-mark">
            <Sparkles size={17} />
          </div>
          <div>
            <div className="brand-title">{text.app.brandTitle}</div>
            <div className="brand-subtitle">{text.app.brandSubtitle}</div>
          </div>
        </div>

        <KnowledgePanel
          totalChunks={kbChunks}
          documents={kbDocs}
          stats={kbStats}
          collections={collections}
          selectedCollection={selectedCollection}
          onSelectCollection={(name) => setSelectedCollection(name)}
          onDeleteDocument={handleDeleteDocument}
          text={text.knowledge}
        />

        <PdfUpload
          persistDir={persistDir}
          onIngested={refreshKnowledge}
          text={text.upload}
        />

        <div className="sidebar-section-title" style={{ marginTop: 20 }}>
          {text.app.runs}
        </div>
        <div className="run-list">
          {sidebarItems.length === 0 ? (
            <div className="empty-sidebar">
              {text.app.emptyRuns}
            </div>
          ) : (
            sidebarItems.map((item) => {
              if (item.kind === "run") {
                const run = item.run;
                return (
                  <div className="run-item-shell" key={item.key}>
                    <button
                      className={
                        run.threadId === selectedThreadId && !activeConversationId
                          ? "run-item run-item-active"
                          : "run-item"
                      }
                      onClick={() => {
                        setSelectedThreadId(run.threadId);
                        setActiveConversationId(null);
                      }}
                    >
                      <RunStatusIcon status={run.status} text={text} />
                      <span className="run-item-text">
                        <span>{run.title}</span>
                        <small>{run.status === "thinking" ? text.app.runningDetail : shortId(run.threadId, text)}</small>
                      </span>
                    </button>
                    {run.status === "thinking" && (
                      <button
                        className="run-cancel-button"
                        onClick={() => handleCancelRun(run.threadId)}
                        title={text.app.cancelRun}
                        aria-label={text.app.cancelRun}
                      >
                        {text.app.cancelShort}
                      </button>
                    )}
                  </div>
                );
              }
              const group = conversationGroups.get(item.conversationId) ?? [];
              const latest = group[0];
              const firstTurn = group[group.length - 1];
              return (
                <div className="run-item-shell" key={item.key}>
                  <button
                    className={
                      item.conversationId === activeConversationId
                        ? "run-item run-item-active"
                        : "run-item"
                    }
                    onClick={() => {
                      setActiveConversationId(item.conversationId);
                      setSelectedThreadId(null);
                    }}
                  >
                    <RunStatusIcon status={latest?.status ?? "completed"} text={text} />
                    <span className="run-item-text">
                      <span>{firstTurn?.title ?? ""}</span>
                      <small>{text.conversation.turnsCount(group.length)}</small>
                    </span>
                  </button>
                  {latest?.status === "thinking" && (
                    <button
                      className="run-cancel-button"
                      onClick={() => handleCancelRun(latest.threadId)}
                      title={text.app.cancelRun}
                      aria-label={text.app.cancelRun}
                    >
                      {text.app.cancelShort}
                    </button>
                  )}
                </div>
              );
            })
          )}
        </div>
      </aside>

      {/* ====== Main Workspace ====== */}
      <section className="workspace">
        <header className="topbar">
          <div>
            <div className="eyebrow">{text.app.agentRun}</div>
            <h1>{text.app.title}</h1>
          </div>
          <div className="topbar-actions">
            <button
              className="language-toggle"
              onClick={() => setLanguage(language === "zh" ? "en" : "zh")}
              aria-label={text.app.languageLabel}
              title={text.app.languageLabel}
            >
              <span className={language === "zh" ? "active" : ""}>中</span>
              <span className={language === "en" ? "active" : ""}>EN</span>
            </button>
            <div className="api-pill">
              <span className="status-dot" />
              {API_BASE_URL}
            </div>
          </div>
        </header>

        {/* Mode Tabs */}
        <div className="mode-tabs">
          <button
            className={`mode-tab ${workflow === "discover" ? "mode-tab-active" : ""}`}
            onClick={() => setWorkflow("discover")}
          >
            {text.mode.discover}
          </button>
          <button
            className={`mode-tab ${workflow === "survey" ? "mode-tab-active" : ""}`}
            onClick={() => setWorkflow("survey")}
          >
            {text.mode.survey}
          </button>
          <button
            className={`mode-tab ${workflow === "qa" ? "mode-tab-active" : ""}`}
            onClick={() => setWorkflow("qa")}
          >
            {text.mode.qa}
          </button>
        </div>

        {workflow === "discover" ? (
          <PaperDiscoveryPanel
            query={paperQuery}
            setQuery={setPaperQuery}
            mode={paperMode}
            setMode={setPaperMode}
            results={paperResults}
            selectedPaperIds={selectedPaperIds}
            statuses={downloadStatuses}
            workflowStatus={paperSearchStatus}
            message={paperWorkflowMessage}
            onSearch={handleSearchPapers}
            onDownloadSelected={handleDownloadSelectedPapers}
            onTogglePaper={togglePaperSelection}
            text={text}
          />
        ) : (
          <>
        <section className="composer">
          <label htmlFor="question">
            {mode === "qa"
              ? text.composer.question
              : text.composer.researchDirection}
          </label>
          <textarea
            id="question"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            rows={3}
            placeholder={
              mode === "qa"
                ? text.composer.questionPlaceholder
                : text.composer.surveyPlaceholder
            }
          />
          <div className="run-controls">
            <label>
              {text.composer.persistDir}
              {persistDirs.length === 0 || customPersistDir ? (
                <div className="persist-dir-custom">
                  <input
                    value={persistDir}
                    onChange={(e) => setPersistDir(e.target.value)}
                    placeholder=".chroma"
                  />
                  {persistDirs.length > 0 && (
                    <button
                      type="button"
                      className="link-button"
                      onClick={() => setCustomPersistDir(false)}
                    >
                      {text.composer.persistDirBackToList}
                    </button>
                  )}
                </div>
              ) : (
                <select
                  value={persistDir}
                  onChange={(e) => {
                    if (e.target.value === "__custom__") {
                      setCustomPersistDir(true);
                    } else {
                      setPersistDir(e.target.value);
                    }
                  }}
                >
                  {!persistDirs.includes(persistDir) && (
                    <option value={persistDir}>{persistDir}</option>
                  )}
                  {persistDirs.map((dir) => (
                    <option key={dir} value={dir}>
                      {dir}
                    </option>
                  ))}
                  <option value="__custom__">
                    {text.composer.persistDirCustomOption}
                  </option>
                </select>
              )}
            </label>
            <label>
              {text.composer.topK}
              <input
                type="number"
                min={1}
                max={20}
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value))}
              />
            </label>
            <label>
              {text.composer.maxRevisions}
              <input
                type="number"
                min={0}
                max={10}
                value={maxRevisions}
                onChange={(e) => setMaxRevisions(Number(e.target.value))}
              />
            </label>
            <button
              type="button"
              className="ghost-button"
              onClick={() => setShowAdvanced((v) => !v)}
            >
              {text.composer.advancedOptions}
            </button>
            <button className="primary-button" onClick={handleStartRun}>
              <Send size={16} />
              {mode === "qa" ? text.composer.ask : text.composer.generateSurvey}
            </button>
          </div>

          {mode === "survey" && (
            <div className="preset-row">
              <label>
                {text.composer.surveyPreset}
                <select
                  value={selectedPresetId}
                  onChange={(e) => setSelectedPresetId(e.target.value)}
                >
                  {surveyPresets.map((preset) => (
                    <option key={preset.preset_id} value={preset.preset_id}>
                      {preset.name}
                    </option>
                  ))}
                </select>
              </label>
              {surveyPresets.find((preset) => preset.preset_id === selectedPresetId) && (
                <small className="hint-text">
                  {surveyPresets.find((preset) => preset.preset_id === selectedPresetId)?.description}
                </small>
              )}
            </div>
          )}

          {showAdvanced && (
            <div className="advanced-options">
              <label>
                <span className="advanced-options-label">
                  {text.composer.alpha}
                  <strong>{alpha.toFixed(2)}</strong>
                </span>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={alpha}
                  onChange={(e) => setAlpha(Number(e.target.value))}
                />
                <small className="hint-text">{text.composer.alphaHint}</small>
              </label>
            </div>
          )}
        </section>

        <section className="answer-panel">
          {activeConversationId ? (
            <ConversationThread
              turns={activeConversationRuns}
              followUpQuestion={followUpQuestion}
              setFollowUpQuestion={setFollowUpQuestion}
              onFollowUp={handleFollowUp}
              onNewConversation={handleNewConversation}
              humanFeedback={humanFeedback}
              setHumanFeedback={setHumanFeedback}
              onResume={handleResume}
              text={text}
            />
          ) : !selectedRun ? (
            <EmptyState text={text} />
          ) : selectedRun.status === "thinking" ? (
            <ThinkingState
              text={text}
              currentNode={selectedRun.currentNode}
              onCancel={() => handleCancelRun(selectedRun.threadId)}
            />
          ) : selectedRun.status === "error" ? (
            <ErrorState
              message={selectedRun.error ?? text.app.requestFailed}
              onRetry={handleRefreshRun}
              text={text}
            />
          ) : selectedRun.status === "canceled" ? (
            <ErrorState
              message={selectedRun.error ?? text.app.runCanceled}
              onRetry={handleRefreshRun}
              text={text}
            />
          ) : (
            <RunResult
              run={selectedRun}
              mode={mode}
              humanFeedback={humanFeedback}
              setHumanFeedback={setHumanFeedback}
              onRefresh={handleRefreshRun}
              onResume={handleResume}
              onExportPdf={handleExportPdf}
              exporting={exporting}
              exportUrl={exportUrl}
              text={text}
            />
          )}
        </section>
          </>
        )}
      </section>

      {/* ====== Right Inspector ====== */}
      <aside className="inspector">
        <Inspector run={effectiveRun} kbDocs={kbDocs} text={text} />
      </aside>
    </main>
  );
}

// ---------------------------------------------------------------------------
// Sub-components
// ---------------------------------------------------------------------------

function RunResult({
  run,
  mode,
  humanFeedback,
  setHumanFeedback,
  onRefresh,
  onResume,
  onExportPdf,
  exporting,
  exportUrl,
  text,
}: {
  run: RunItem;
  mode: "qa" | "survey";
  humanFeedback: string;
  setHumanFeedback: (v: string) => void;
  onRefresh: () => void;
  onResume: (d: "accept" | "revise") => void;
  onExportPdf: () => void;
  exporting: boolean;
  exportUrl: string | null;
  text: AppMessages;
}) {
  const response = run.response;
  const humanReview = response?.human_review;
  return (
    <>
      <div className="panel-header">
        <div>
          <div className="eyebrow">{text.result.eyebrow}</div>
          <h2>
            {run.status === "completed"
              ? text.result.completed
              : text.result.humanReview}
          </h2>
        </div>
        <div className="panel-header-actions">
          {run.status === "completed" && mode === "survey" && (
            <>
              {exportUrl ? (
                <a
                  href={exportUrl}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="ghost-button"
                >
                  <Download size={16} />
                  {text.result.downloadPdf}
                </a>
              ) : (
                <button
                  className="ghost-button"
                  onClick={onExportPdf}
                  disabled={exporting}
                >
                  <FileText size={16} />
                  {exporting ? text.result.exporting : text.result.exportPdf}
                </button>
              )}
            </>
          )}
          <button className="ghost-button" onClick={onRefresh}>
            <RefreshCcw size={16} />
            {text.result.refresh}
          </button>
        </div>
      </div>

      {run.status === "human_review_required" && humanReview ? (
        <HumanReviewCard
          payload={humanReview}
          humanFeedback={humanFeedback}
          setHumanFeedback={setHumanFeedback}
          onResume={onResume}
          text={text}
        />
      ) : (
        <article className="answer-card markdown-body">
          <Markdown>{response?.answer || text.result.noAnswer}</Markdown>
        </article>
      )}
    </>
  );
}

function HumanReviewCard({
  payload,
  humanFeedback,
  setHumanFeedback,
  onResume,
  text,
}: {
  payload: HumanReviewPayload;
  humanFeedback: string;
  setHumanFeedback: (v: string) => void;
  onResume: (d: "accept" | "revise") => void;
  text: AppMessages;
}) {
  return (
    <div className="human-review-card">
      <div className="review-banner">
        <AlertCircle size={18} />
        <span>{text.humanReview.required}</span>
      </div>
      <article className="answer-card markdown-body">
        <Markdown>{payload.answer || text.humanReview.noDraft}</Markdown>
      </article>
      <div className="feedback-stack">
        <FeedbackLine
          label={text.humanReview.review}
          content={payload.review_feedback}
        />
        <FeedbackLine
          label={text.humanReview.citation}
          content={payload.citation_validation_feedback}
        />
        <FeedbackLine
          label={text.humanReview.external}
          content={payload.external_review_feedback}
        />
      </div>
      <label className="feedback-input">
        {text.humanReview.feedbackLabel}
        <textarea
          value={humanFeedback}
          onChange={(e) => setHumanFeedback(e.target.value)}
          rows={3}
          placeholder={text.humanReview.feedbackPlaceholder}
        />
      </label>
      <div className="button-row">
        <button className="secondary-button" onClick={() => onResume("accept")}>
          <CheckCircle2 size={16} />
          {text.humanReview.accept}
        </button>
        <button
          className="primary-button"
          disabled={!humanFeedback.trim()}
          onClick={() => onResume("revise")}
        >
          <RotateCcw size={16} />
          {text.humanReview.revise}
        </button>
      </div>
    </div>
  );
}

function ConversationThread({
  turns,
  followUpQuestion,
  setFollowUpQuestion,
  onFollowUp,
  onNewConversation,
  humanFeedback,
  setHumanFeedback,
  onResume,
  text,
}: {
  turns: RunItem[];
  followUpQuestion: string;
  setFollowUpQuestion: (v: string) => void;
  onFollowUp: () => void;
  onNewConversation: () => void;
  humanFeedback: string;
  setHumanFeedback: (v: string) => void;
  onResume: (d: "accept" | "revise") => void;
  text: AppMessages;
}) {
  const latest = turns[turns.length - 1];
  const isBusy = latest?.status === "thinking";
  const needsReview = latest?.status === "human_review_required";

  return (
    <div className="conversation-thread">
      <div className="conversation-header">
        <button className="ghost-button" onClick={onNewConversation}>
          <Sparkles size={16} />
          {text.conversation.newConversation}
        </button>
      </div>

      {turns.map((turn) => (
        <div key={turn.threadId} className="chat-turn">
          <div className="chat-bubble chat-bubble-user">
            <span className="chat-bubble-label">{text.conversation.userLabel}</span>
            {turn.title}
          </div>
          {turn.status === "thinking" ? (
            <div className="chat-bubble chat-bubble-assistant chat-bubble-pending">
              <span className="spinner" />
              {text.states.thinkingBody}
            </div>
          ) : turn.status === "error" ? (
            <div className="chat-bubble chat-bubble-assistant chat-bubble-error">
              <span className="chat-bubble-label">{text.conversation.assistantLabel}</span>
              {turn.error ?? text.app.requestFailed}
            </div>
          ) : turn.status === "canceled" ? (
            <div className="chat-bubble chat-bubble-assistant chat-bubble-error">
              <span className="chat-bubble-label">{text.conversation.assistantLabel}</span>
              {turn.error ?? text.app.runCanceled}
            </div>
          ) : turn.status === "human_review_required" ? (
            <div className="chat-bubble chat-bubble-assistant markdown-body">
              <span className="chat-bubble-label">{text.conversation.assistantLabel}</span>
              <Markdown>{turn.response?.human_review?.answer || text.humanReview.noDraft}</Markdown>
            </div>
          ) : (
            <div className="chat-bubble chat-bubble-assistant markdown-body">
              <span className="chat-bubble-label">{text.conversation.assistantLabel}</span>
              <Markdown>{turn.response?.answer || text.result.noAnswer}</Markdown>
            </div>
          )}
        </div>
      ))}

      {needsReview && latest.response?.human_review && (
        <HumanReviewCard
          payload={latest.response.human_review}
          humanFeedback={humanFeedback}
          setHumanFeedback={setHumanFeedback}
          onResume={onResume}
          text={text}
        />
      )}

      {!isBusy && !needsReview && (
        <div className="follow-up-box">
          <textarea
            rows={2}
            value={followUpQuestion}
            onChange={(e) => setFollowUpQuestion(e.target.value)}
            placeholder={text.conversation.followUpPlaceholder}
          />
          <button
            className="primary-button"
            onClick={onFollowUp}
            disabled={!followUpQuestion.trim()}
          >
            <Send size={16} />
            {text.conversation.followUp}
          </button>
        </div>
      )}
    </div>
  );
}

function PaperDiscoveryPanel({
  query,
  setQuery,
  mode,
  setMode,
  results,
  selectedPaperIds,
  statuses,
  workflowStatus,
  message,
  onSearch,
  onDownloadSelected,
  onTogglePaper,
  text,
}: {
  query: string;
  setQuery: (value: string) => void;
  mode: "frontier" | "corpus_3y";
  setMode: (value: "frontier" | "corpus_3y") => void;
  results: PaperResult[];
  selectedPaperIds: Set<string>;
  statuses: SearchDownloadStatus[];
  workflowStatus: "idle" | "searching" | "downloading" | "error";
  message: string;
  onSearch: () => void;
  onDownloadSelected: () => void;
  onTogglePaper: (paper: PaperResult) => void;
  text: AppMessages;
}) {
  const selectedCount = selectedPaperIds.size;
  const isBusy = workflowStatus === "searching" || workflowStatus === "downloading";

  return (
    <section className="paper-discovery">
      <div className="paper-discovery-header">
        <div>
          <div className="eyebrow">{text.paperDiscovery.eyebrow}</div>
          <h2>{text.paperDiscovery.title}</h2>
        </div>
        <button
          className="secondary-button"
          onClick={onDownloadSelected}
          disabled={isBusy || selectedCount === 0}
        >
          <Download size={16} />
          {text.paperDiscovery.downloadSelected(selectedCount)}
        </button>
      </div>

      <div className="paper-search-row">
        <label>
          {text.paperDiscovery.query}
          <input
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder={text.paperDiscovery.queryPlaceholder}
          />
        </label>
        <label>
          {text.paperDiscovery.mode}
          <select value={mode} onChange={(e) => setMode(e.target.value as typeof mode)}>
            <option value="frontier">{text.paperDiscovery.modes.frontier}</option>
            <option value="corpus_3y">{text.paperDiscovery.modes.corpus_3y}</option>
          </select>
        </label>
        <button className="primary-button" onClick={onSearch} disabled={isBusy || !query.trim()}>
          <RefreshCcw size={16} />
          {workflowStatus === "searching" ? text.paperDiscovery.searching : text.paperDiscovery.search}
        </button>
      </div>

      {message && (
        <div className={workflowStatus === "error" ? "warning-box" : "muted-box"}>
          {message}
        </div>
      )}

      {statuses.length > 0 && (
        <div className="download-status-list">
          {statuses.map((status) => (
            <div className={`download-status download-status-${status.status}`} key={`${status.title}-${status.status}`}>
              <strong>{status.title}</strong>
              <span>{status.status}</span>
              {status.reason && <small>{status.reason}</small>}
            </div>
          ))}
        </div>
      )}

      {results.length === 0 ? (
        <div className="muted-box">{text.paperDiscovery.empty}</div>
      ) : (
        <div className="paper-result-list">
          {results.map((paper) => {
            const key = paperKey(paper);
            const selected = selectedPaperIds.has(key);
            return (
              <label className="paper-result-item" key={key}>
                <input
                  type="checkbox"
                  checked={selected}
                  onChange={() => onTogglePaper(paper)}
                />
                <span className="paper-result-main">
                  <strong>{paper.title}</strong>
                  <small>
                    {paper.mode || text.paperDiscovery.uncategorized}
                    {" · "}
                    {paper.source || text.paperDiscovery.unknownSource}
                    {" · "}
                    {paper.year || "-"}
                    {" · "}
                    {text.paperDiscovery.citations(paper.citation_count)}
                  </small>
                  {!paper.pdf_url && (
                    <small className="warning-text">{text.paperDiscovery.noPdf}</small>
                  )}
                </span>
              </label>
            );
          })}
        </div>
      )}
    </section>
  );
}

function Inspector({
  run,
  kbDocs,
  text,
}: {
  run: RunItem | null;
  kbDocs: KnowledgeDocument[];
  text: AppMessages;
}) {
  const response = run?.response;
  const citations = response?.citations ?? response?.human_review?.citations ?? [];
  const review = response?.review;
  const trace = response?.node_trace ?? extractTrace(response);
  const currentNode = run?.currentNode || response?.current_node || "";

  return (
    <div className="inspector-inner">
      <section>
        <div className="inspector-title">
          <Sparkles size={16} />
          {text.inspector.agentFlow}
        </div>
        <AgentFlowViz
          trace={trace}
          currentNode={currentNode}
          labels={text.agentFlow.nodes}
        />
      </section>

      <section>
        <div className="inspector-title">
          <FileText size={16} />
          {text.inspector.citations}
        </div>
        <CitationList citations={citations} kbDocs={kbDocs} text={text} />
      </section>

      <section>
        <div className="inspector-title">
          <ClipboardList size={16} />
          {text.inspector.reviewStatus}
        </div>
        <ReviewGrid review={review} status={run?.status} text={text} />
      </section>
    </div>
  );
}

function CitationList({
  citations,
  kbDocs,
  text,
}: {
  citations: Citation[];
  kbDocs: KnowledgeDocument[];
  text: AppMessages;
}) {
  if (!citations.length)
    return <div className="muted-box">{text.citations.empty}</div>;

  // 从 kbDocs 获取 arxiv_url 映射
  const arxivMap = useMemo(() => {
    const m = new Map<string, string>();
    for (const doc of kbDocs) {
      if (doc.arxiv_url) m.set(doc.source, doc.arxiv_url);
    }
    return m;
  }, [kbDocs]);

  return (
    <div className="citation-list">
      {citations.map((c) => {
        const arxivUrl = arxivMap.get(c.source);
        const fileUrl = getFileUrl(c.source);

        return (
          <div className="citation-item" key={`${c.label}-${c.chunk_id}`}>
            <strong>[{c.label}]</strong>
            <span className="citation-source">{c.source}</span>
            <small>
              {text.citations.page} {c.page_number} / {c.chunk_id}
            </small>
            <div className="citation-links">
              {arxivUrl && (
                <a
                  href={arxivUrl}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="citation-link"
                  title={text.citations.openArxiv}
                >
                  <ExternalLink size={11} />
                  arXiv
                </a>
              )}
              <a
                href={fileUrl}
                target="_blank"
                rel="noopener noreferrer"
                className="citation-link"
                title={text.citations.downloadPdf}
              >
                <Download size={11} />
                PDF
              </a>
            </div>
          </div>
        );
      })}
    </div>
  );
}

function ReviewGrid({
  review,
  status,
  text,
}: {
  review?: ReviewState;
  status?: RunStatus;
  text: AppMessages;
}) {
  return (
    <div className="review-grid">
      <StatusRow
        label={text.review.run}
        value={formatRunStatus(status, text)}
      />
      <StatusRow
        label={text.review.format}
        value={formatBool(review?.review_passed, text)}
      />
      <StatusRow
        label={text.review.citation}
        value={formatBool(review?.citation_validation_passed, text)}
      />
      <StatusRow
        label={text.review.external}
        value={formatBool(review?.external_review_passed, text)}
      />
      <StatusRow
        label={text.review.revisions}
        value={`${review?.revision_count ?? 0}/${review?.max_revisions ?? 2}`}
      />
    </div>
  );
}

function EmptyState({ text }: { text: AppMessages }) {
  return (
    <div className="empty-state">
      <Sparkles size={22} />
      <h2>{text.states.emptyTitle}</h2>
      <p>{text.states.emptyBody}</p>
    </div>
  );
}

function ThinkingState({
  text,
  currentNode,
  onCancel,
}: {
  text: AppMessages;
  currentNode?: string;
  onCancel: () => void;
}) {
  const nodeLabel = currentNode
    ? text.agentFlow.nodes[currentNode as keyof typeof text.agentFlow.nodes] || currentNode
    : "";

  return (
    <div className="thinking-state">
      <span className="large-spinner" />
      <h2>{text.states.thinkingTitle}</h2>
      <p>{text.states.thinkingBody}</p>
      {nodeLabel && (
        <div className="thinking-node-label">{nodeLabel}...</div>
      )}
      <button className="secondary-button" onClick={onCancel}>
        {text.app.cancelRun}
      </button>
    </div>
  );
}

function ErrorState({
  message,
  onRetry,
  text,
}: {
  message: string;
  onRetry: () => void;
  text: AppMessages;
}) {
  return (
    <div className="error-state">
      <AlertCircle size={22} />
      <h2>{text.states.errorTitle}</h2>
      <p>{message}</p>
      <button className="secondary-button" onClick={onRetry}>
        <RefreshCcw size={16} />
        {text.states.retry}
      </button>
    </div>
  );
}

function RunStatusIcon({
  status,
  text,
}: {
  status: RunStatus;
  text: AppMessages;
}) {
  if (status === "thinking")
    return <span className="spinner" aria-label={text.review.thinking} />;
  if (status === "error")
    return <AlertCircle size={15} className="status-error" />;
  if (status === "canceled")
    return <CircleDashed size={15} className="status-canceled" />;
  if (status === "human_review_required")
    return <CircleDashed size={15} className="status-review" />;
  return <CheckCircle2 size={15} className="status-done" />;
}

function FeedbackLine({
  label,
  content,
}: {
  label: string;
  content?: string;
}) {
  if (!content) return null;
  return (
    <div className="feedback-line">
      <strong>{label}</strong>
      <span>{content}</span>
    </div>
  );
}

function StatusRow({ label, value }: { label: string; value: string }) {
  return (
    <div className="status-row">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function responseToRun(
  response: RunResponse,
  title: string,
  conversationId?: string
): RunItem {
  let status: RunStatus;
  if (response.status === "human_review_required") {
    status = "human_review_required";
  } else if (response.status === "error") {
    status = "error";
  } else if (response.status === "thinking") {
    status = "thinking";
  } else if (response.status === "canceled") {
    status = "canceled";
  } else {
    status = "completed";
  }

  return {
    threadId: response.thread_id,
    title,
    status,
    response,
    currentNode: response.current_node || "",
    error: response.error,
    conversationId: conversationId ?? response.conversation_id ?? undefined,
  };
}

function errorToMessage(error: unknown, text: AppMessages) {
  return error instanceof Error ? error.message : text.app.unknownError;
}

function shortId(threadId: string, text: AppMessages) {
  if (threadId.startsWith("pending-") || threadId.startsWith("error-")) return text.app.thinkingId;
  return threadId.slice(0, 8);
}

function paperKey(paper: PaperResult) {
  return paper.arxiv_id || paper.paper_id || paper.title.trim().toLowerCase();
}

function formatBool(value: boolean | undefined, text: AppMessages) {
  if (value === true) return text.review.passed;
  if (value === false) return text.review.failed;
  return text.review.pending;
}

function formatRunStatus(status: RunStatus | undefined, text: AppMessages) {
  if (!status) return text.review.idle;
  return text.review[status];
}

function extractTrace(response?: RunResponse) {
  const stateTrace = response?.state?.node_trace;
  return Array.isArray(stateTrace) ? stateTrace.map(String) : [];
}
