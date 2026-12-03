"""
experiment_registry -- 实验结果落盘与对比（E4）

职责：每次代码实验执行后的 stdout/stderr/产生文件，落盘到 experiments/{id}/，
  并在 experiments/registry.json 里记一条索引，供前端列出历史实验、做数值对比。
设计意图：
  复用 papers/manifest.json 的轻量 JSON 落盘惯例——实验是同步执行（用户点一次
  跑一次，不像 Agent run 要后台线程+轮询），不存在并发写入冲突，不需要像
  run_registry.py 那样上 sqlite。
  数值对比依赖一个约定：脚本如果想让自己的结果能被结构化比较，就把数值写到
  当前目录下的 result.json（一个 {指标名: 数值} 的扁平字典）；没有这个文件
  时 metrics 就是空字典，前端只展示 stdout，不强制用户遵守这个约定。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_EXPERIMENTS_DIR = Path("experiments")
DEFAULT_REGISTRY_PATH = DEFAULT_EXPERIMENTS_DIR / "registry.json"
_RESULT_FILENAME = "result.json"


@dataclass
class ExperimentRecord:
    experiment_id: str
    title: str
    code: str
    stdout: str
    stderr: str
    returncode: int
    timed_out: bool
    artifacts: list[str] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)
    created_at: str = ""


def load_registry(path: Path = DEFAULT_REGISTRY_PATH) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_registry(registry: dict[str, dict[str, Any]], path: Path = DEFAULT_REGISTRY_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")


def extract_metrics(artifacts_dir: Path, generated_files: list[str]) -> dict[str, float]:
    """约定：脚本把 result.json（扁平数值字典）写到当前目录，就能进对比表。"""
    if _RESULT_FILENAME not in generated_files:
        return {}
    try:
        raw = json.loads((artifacts_dir / _RESULT_FILENAME).read_text(encoding="utf-8"))
        return {k: float(v) for k, v in raw.items() if isinstance(v, (int, float))}
    except Exception:
        return {}


def record_experiment(
    experiment_id: str,
    title: str,
    code: str,
    run_result: dict[str, Any],
    metrics: dict[str, float] | None = None,
    registry_path: Path = DEFAULT_REGISTRY_PATH,
) -> ExperimentRecord:
    """把一次执行结果写入索引。artifacts 本身已经由 code_runner 复制到 experiments/{id}/。"""
    record = ExperimentRecord(
        experiment_id=experiment_id,
        title=title or f"experiment-{experiment_id}",
        code=code,
        stdout=run_result.get("stdout", ""),
        stderr=run_result.get("stderr", ""),
        returncode=run_result.get("returncode", -1),
        timed_out=run_result.get("timed_out", False),
        artifacts=run_result.get("generated_files", []),
        metrics=metrics or {},
        created_at=datetime.now(timezone.utc).isoformat(),
    )

    registry = load_registry(registry_path)
    registry[experiment_id] = asdict(record)
    save_registry(registry, registry_path)
    return record


def list_experiments(registry_path: Path = DEFAULT_REGISTRY_PATH) -> list[dict[str, Any]]:
    registry = load_registry(registry_path)
    return sorted(registry.values(), key=lambda r: r["created_at"], reverse=True)


def get_experiment(
    experiment_id: str, registry_path: Path = DEFAULT_REGISTRY_PATH
) -> dict[str, Any] | None:
    return load_registry(registry_path).get(experiment_id)
