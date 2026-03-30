"""
Load corpus files, chunk, embed via Hugging Face Inference, and persist to Chroma.

Run from anywhere; paths are resolved relative to the backend root:

    python scripts/ingest.py

Requires HF_API_KEY and the same env as the API (see .env.example).
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parent.parent


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Ingest data: load, chunk, embed, Chroma index.",
    )
    p.add_argument(
        "--data-dir",
        type=Path,
        default=BACKEND_ROOT / "data",
        help="Corpus directory (default: backend/data).",
    )
    p.add_argument(
        "--no-reset",
        action="store_true",
        help="Keep existing Chroma files (default: delete DB first for a full re-embed).",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    os.chdir(BACKEND_ROOT)
    if str(BACKEND_ROOT) not in sys.path:
        sys.path.insert(0, str(BACKEND_ROOT))

    from src.config import settings
    from src.ingestion.chunker import chunk_documents
    from src.ingestion.loader import load_documents
    from src.vectorstore.store import get_vectorstore

    if not settings.HF_API_KEY:
        raise SystemExit("HF_API_KEY is missing; set it in .env for embeddings.")

    data_dir = args.data_dir.resolve()
    if not data_dir.is_dir():
        raise SystemExit(f"Data directory not found: {data_dir}")

    chroma_path = Path(settings.CHROMA_DIR)
    if not chroma_path.is_absolute():
        chroma_path = (BACKEND_ROOT / chroma_path).resolve()

    if not args.no_reset and chroma_path.exists():
        shutil.rmtree(chroma_path)
        print(f"Cleared Chroma store: {chroma_path}")

    print(f"Loading from {data_dir} ...")
    docs = load_documents(str(data_dir))
    if not docs:
        raise SystemExit("No documents loaded; check --data-dir and file types.")
    print(f"  {len(docs)} file-level document(s)")

    print("Chunking ...")
    chunks = chunk_documents(docs)
    print(f"  {len(chunks)} chunk(s)")

    print(
        f"Embedding ({settings.EMBEDDING_MODEL}) and writing index to {chroma_path} ...",
    )
    get_vectorstore(chunks)
    print("Done.")


if __name__ == "__main__":
    main()
