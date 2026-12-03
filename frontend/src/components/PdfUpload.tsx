/**
 * PdfUpload -- PDF 上传组件
 *
 * 支持拖拽或文件选择，上传后调用 POST /ingest，
 * 显示处理进度和结果，成功后触发知识库刷新。
 */

import { Upload } from "lucide-react";
import { useCallback, useRef, useState } from "react";
import { IngestResponse, ingestPdf } from "../api";
import { AppMessages } from "../i18n";

export function PdfUpload({
  persistDir,
  onIngested,
  text,
}: {
  persistDir: string;
  onIngested: () => void;
  text: AppMessages["upload"];
}) {
  const [dragging, setDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [result, setResult] = useState<IngestResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  const handleFile = useCallback(
    async (file: File) => {
      setUploading(true);
      setResult(null);
      setError(null);
      try {
        const res = await ingestPdf(file, persistDir);
        setResult(res);
        onIngested();
      } catch (err) {
        setError(err instanceof Error ? err.message : text.uploadFailed);
      } finally {
        setUploading(false);
      }
    },
    [persistDir, onIngested, text.uploadFailed]
  );

  return (
    <div className="pdf-upload">
      <div
        className={`drop-zone ${dragging ? "drop-zone-active" : ""}`}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          const file = e.dataTransfer.files[0];
          if (file) handleFile(file);
        }}
        onClick={() => inputRef.current?.click()}
      >
        <input
          ref={inputRef}
          type="file"
          accept=".pdf"
          style={{ display: "none" }}
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) handleFile(file);
            e.target.value = "";
          }}
        />
        <Upload size={18} />
        <span>{uploading ? text.processing : text.dropOrClick}</span>
      </div>

      {result && (
        <div className="upload-result upload-success">
          {text.result(result.filename, result.chunks, result.pages)}
        </div>
      )}
      {error && <div className="upload-result upload-error">{error}</div>}
    </div>
  );
}
