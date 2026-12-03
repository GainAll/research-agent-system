"""Download the BGE-M3 embedding model from ModelScope."""

from __future__ import annotations

import argparse
from pathlib import Path

from modelscope import snapshot_download


DEFAULT_MODEL_ID = "BAAI/bge-m3"
DEFAULT_OUTPUT_DIR = Path("models/bge-m3")


def download_model(model_id: str, output_dir: Path) -> Path:
    """Download a ModelScope model into a stable local project directory."""
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    model_dir = snapshot_download(
        model_id=model_id,
        local_dir=str(output_dir),
    )
    return Path(model_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download BGE-M3 from ModelScope for local embedding."
    )
    parser.add_argument(
        "--model-id", default=DEFAULT_MODEL_ID,
        help=f"ModelScope model id. Default: {DEFAULT_MODEL_ID}",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
        help=f"Local output directory. Default: {DEFAULT_OUTPUT_DIR}",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_dir = download_model(model_id=args.model_id, output_dir=args.output_dir)
    print(f"Model downloaded to: {model_dir}")


if __name__ == "__main__":
    main()
