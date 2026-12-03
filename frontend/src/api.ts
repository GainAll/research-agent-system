export const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL ?? "http://127.0.0.1:8010";

export type RunStatus =
  | "thinking"
  | "completed"
  | "human_review_required"
  | "error"
  | "canceled";

export type Citation = {
  label: string;
  source: string;
  page_number: number;
  chunk_id: string;
};

export type ReviewState = {
  review_passed?: boolean;
  citation_validation_passed?: boolean;
  external_review_passed?: boolean;
  review_feedback?: string;
  citation_validation_feedback?: string;
  external_review_feedback?: string;
  revision_count?: number;
  max_revisions?: number;
};

export type HumanReviewPayload = {
  answer?: string;
  review_feedback?: string;
  citation_validation_feedback?: string;
  external_review_feedback?: string;
  citations?: Citation[];
  revision_count?: number;
  max_revisions?: number;
  allowed_decisions?: string[];
};

export type RunResponse = {
  thread_id: string;
  status: RunStatus;
  current_node?: string;
  answer?: string;
  citations?: Citation[];
  review?: ReviewState;
  node_trace?: string[];
  human_review?: HumanReviewPayload;
  state?: Record<string, unknown>;
  error?: string;
  // D2：同一个 conversation_id 串联多轮追问，后端按此分组注入对话历史
  conversation_id?: string | null;
};

export type IngestResponse = {
  filename: string;
  pages: number;
  chunks: number;
  message: string;
  arxiv_url?: string;
};

export type KnowledgeDocument = {
  source: string;
  chunks: number;
  pages: number;
  arxiv_url?: string;
  origin?: string;
  trusted_source_id?: string;
  paper_category?: string;
  paper_title?: string;
  pdf_url?: string;
  year?: number;
  citation_count?: number;
};

export type KnowledgeResponse = {
  total_chunks: number;
  documents: KnowledgeDocument[];
};

export type CollectionInfo = {
  name: string;
  count: number;
};

export type RunSummary = {
  thread_id: string;
  title: string;
  mode: "qa" | "survey";
  status: RunStatus;
  error?: string | null;
  created_at: string;
  updated_at: string;
  conversation_id?: string | null;
};

export async function listRuns(): Promise<{ runs: RunSummary[] }> {
  return requestJson("/runs");
}

export async function createRun(payload: {
  question: string;
  persist_dir: string;
  top_k: number;
  max_revisions: number;
  mode: "qa" | "survey";
  conversation_id?: string;
  alpha?: number;
  preset_id?: string;
}): Promise<RunResponse> {
  return requestJson("/runs", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

// D2 追问场景下需要在前端生成 conversation_id 后立即用它分组展示，
// 不能等后端返回--所以用浏览器原生 randomUUID 而不是依赖接口往返
export function generateConversationId(): string {
  return crypto.randomUUID();
}

export async function getRun(threadId: string): Promise<RunResponse> {
  return requestJson(`/runs/${threadId}`);
}

export async function resumeRun(
  threadId: string,
  payload: { human_decision: "accept" | "revise"; human_feedback?: string }
): Promise<RunResponse> {
  return requestJson(`/runs/${threadId}/resume`, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function cancelRun(threadId: string): Promise<RunResponse> {
  return requestJson(`/runs/${threadId}/cancel`, {
    method: "POST",
  });
}

export async function ingestPdf(
  file: File,
  persistDir: string = ".chroma",
  collectionName: string = "research_chunks"
): Promise<IngestResponse> {
  const formData = new FormData();
  formData.append("file", file);
  const params = new URLSearchParams({
    persist_dir: persistDir,
    collection_name: collectionName,
  });
  const response = await fetch(`${API_BASE_URL}/ingest?${params}`, {
    method: "POST",
    body: formData,
  });
  if (!response.ok) {
    const text = await response.text();
    throw new Error(text || `Ingest failed with status ${response.status}`);
  }
  return response.json();
}

export async function listPersistDirs(): Promise<{ persist_dirs: string[] }> {
  return requestJson("/knowledge/persist-dirs");
}

export async function getCollections(
  persistDir: string = ".chroma"
): Promise<{ collections: CollectionInfo[] }> {
  return requestJson(
    `/knowledge/collections?persist_dir=${encodeURIComponent(persistDir)}`
  );
}

export async function getCollectionDocuments(
  collectionName: string,
  persistDir: string = ".chroma"
): Promise<KnowledgeResponse> {
  const params = new URLSearchParams({ persist_dir: persistDir });
  return requestJson(`/knowledge/${encodeURIComponent(collectionName)}/documents?${params}`);
}

export type DocDensity = {
  source: string;
  avg_density: number;
};

export type CollectionStats = {
  total_chunks: number;
  section_distribution: Record<string, number>;
  density_distribution: Record<string, number>;
  avg_density_per_doc: DocDensity[];
};

export async function getCollectionStats(
  collectionName: string,
  persistDir: string = ".chroma"
): Promise<CollectionStats> {
  const params = new URLSearchParams({ persist_dir: persistDir });
  return requestJson(`/knowledge/${encodeURIComponent(collectionName)}/stats?${params}`);
}

export type SurveyPreset = {
  preset_id: string;
  name: string;
  description: string;
  required_sections: string[];
  provenance: string;
  source_url?: string;
  license_note?: string;
};

export async function getSurveyPresets(): Promise<{ presets: SurveyPreset[] }> {
  return requestJson("/survey/presets");
}

export type PaperSearchMode = "frontier" | "corpus_3y";

export type PaperResult = {
  title: string;
  authors: string[];
  year: number;
  abstract: string;
  citation_count: number;
  source: string;
  paper_id: string;
  pdf_url?: string | null;
  arxiv_id?: string | null;
  mode: string;
  venue?: string;
  is_oa?: boolean;
  venue_type?: string;
};

export type SearchDownloadStatus = {
  title: string;
  status: "ingested" | "skipped" | "unsafe_download_rejected" | "download_failed" | "ingest_failed";
  filename?: string;
  chunks?: number;
  skipped_duplicates?: number;
  reason?: string;
};

export async function searchPapers(payload: {
  query: string;
  mode: PaperSearchMode;
  limit?: number;
}): Promise<{ results: PaperResult[] }> {
  return requestJson("/search", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function downloadPapers(payload: {
  papers: PaperResult[];
  persist_dir: string;
  collection_name?: string;
  enable_density_scoring?: boolean;
}): Promise<{ results: SearchDownloadStatus[] }> {
  return requestJson("/search/download", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function deleteDocument(
  collectionName: string,
  source: string,
  persistDir: string = ".chroma"
): Promise<{ deleted_chunks: number; source: string }> {
  const params = new URLSearchParams({ persist_dir: persistDir });
  return requestJson(
    `/knowledge/${encodeURIComponent(collectionName)}/documents/${encodeURIComponent(source)}?${params}`,
    { method: "DELETE" }
  );
}

export async function exportPdf(
  content: string,
  title: string = "survey"
): Promise<{ filename: string; path: string; download_url: string }> {
  return requestJson("/export/pdf", {
    method: "POST",
    body: JSON.stringify({ content, title }),
  });
}

export function getFileUrl(filename: string): string {
  return `${API_BASE_URL}/files/${encodeURIComponent(filename)}`;
}

export function getExportDownloadUrl(downloadUrl: string): string {
  return `${API_BASE_URL}${downloadUrl}`;
}

async function requestJson(path: string, init?: RequestInit) {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    headers: {
      "Content-Type": "application/json",
      ...init?.headers,
    },
    ...init,
  });
  if (!response.ok) {
    const text = await response.text();
    throw new Error(text || `Request failed with status ${response.status}`);
  }
  return response.json();
}
