from __future__ import annotations

import hashlib
import json
import pickle
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Any

import faiss
import numpy as np
import pdfplumber
import torch
from sentence_transformers import SentenceTransformer, CrossEncoder


# ============================================================
# CONFIGURATION
# ============================================================

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"

CACHE_DIR = Path(".rag_cache")

TARGET_CHARS = 2400
MAX_CHARS = 3200
OVERLAP_CHARS = 450

RETRIEVAL_TOP_K = 12
FINAL_TOP_K = 4

EMBEDDING_DEVICE = "cpu"
RERANKER_DEVICE = "cpu"

# Stable CPU inference on macOS.
torch.set_num_threads(1)


# ============================================================
# DATA MODEL
# ============================================================

@dataclass
class RAGChunk:
    chunk_id: int
    page_number: int
    text: str
    source: str


# ============================================================
# MODEL LOADING
# ============================================================

_embedding_model = None
_reranker_model = None


def get_embedding_model() -> SentenceTransformer:
    global _embedding_model

    if _embedding_model is None:
        _embedding_model = SentenceTransformer(
            EMBEDDING_MODEL,
            device=EMBEDDING_DEVICE,
        )

    return _embedding_model


def get_reranker_model() -> CrossEncoder:
    global _reranker_model

    if _reranker_model is None:
        _reranker_model = CrossEncoder(
            RERANKER_MODEL,
            device=RERANKER_DEVICE,
        )

    return _reranker_model


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_text(text: str) -> str:
    """Clean extracted PDF text while preserving readable structure."""

    if not text:
        return ""

    text = text.replace("\x00", " ")

    # Normalize whitespace.
    text = re.sub(r"[ \t]+", " ", text)

    # Remove excessive blank lines.
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# ============================================================
# PDF EXTRACTION
# ============================================================

def extract_pages(pdf_path: str) -> List[Dict[str, Any]]:
    """
    Extract PDF text while preserving page numbers.
    """

    pages = []

    with pdfplumber.open(pdf_path) as pdf:

        for page_number, page in enumerate(pdf.pages, start=1):

            text = page.extract_text()

            if not text:
                continue

            text = normalize_text(text)

            if not text:
                continue

            pages.append(
                {
                    "page_number": page_number,
                    "text": text,
                }
            )

    return pages


# ============================================================
# SEMANTIC / PARAGRAPH CHUNKING
# ============================================================

def split_long_text(
    text: str,
    target_chars: int = TARGET_CHARS,
    max_chars: int = MAX_CHARS,
    overlap_chars: int = OVERLAP_CHARS,
) -> List[str]:
    """
    Split long text without cutting aggressively through sentences.
    """

    if len(text) <= max_chars:
        return [text.strip()]

    paragraphs = [
        p.strip()
        for p in re.split(r"\n\s*\n", text)
        if p.strip()
    ]

    chunks = []
    current = ""

    for paragraph in paragraphs:

        if not current:
            current = paragraph
            continue

        candidate = f"{current}\n\n{paragraph}"

        if len(candidate) <= target_chars:
            current = candidate
            continue

        if current:
            chunks.append(current.strip())

        # Paragraph itself is too large.
        if len(paragraph) > max_chars:

            start = 0

            while start < len(paragraph):

                end = min(
                    start + max_chars,
                    len(paragraph),
                )

                piece = paragraph[start:end].strip()

                if piece:
                    chunks.append(piece)

                if end >= len(paragraph):
                    break

                start = max(
                    end - overlap_chars,
                    start + 1,
                )

            current = ""

        else:
            current = paragraph

    if current:
        chunks.append(current.strip())

    return chunks


def build_chunks(pdf_path: str) -> List[RAGChunk]:
    """
    Build page-aware chunks from the PDF.
    """

    pages = extract_pages(pdf_path)

    chunks: List[RAGChunk] = []

    chunk_id = 0

    source_name = Path(pdf_path).name

    for page in pages:

        page_number = page["page_number"]
        page_text = page["text"]

        page_chunks = split_long_text(page_text)

        for chunk_text in page_chunks:

            if not chunk_text.strip():
                continue

            chunks.append(
                RAGChunk(
                    chunk_id=chunk_id,
                    page_number=page_number,
                    text=chunk_text,
                    source=source_name,
                )
            )

            chunk_id += 1

    return chunks


# ============================================================
# CACHE MANAGEMENT
# ============================================================

def document_hash(pdf_path: str) -> str:
    """Generate a stable hash for the current document."""

    hasher = hashlib.sha256()

    with open(pdf_path, "rb") as f:

        while True:

            block = f.read(1024 * 1024)

            if not block:
                break

            hasher.update(block)

    return hasher.hexdigest()


def cache_paths(doc_hash: str):

    CACHE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    return {
        "index": CACHE_DIR / f"{doc_hash}.faiss",
        "chunks": CACHE_DIR / f"{doc_hash}.pkl",
        "manifest": CACHE_DIR / f"{doc_hash}.json",
    }


# ============================================================
# RAG ENGINE
# ============================================================

class RAGEngine:

    def __init__(self, pdf_path: str):

        self.pdf_path = str(pdf_path)

        if not Path(self.pdf_path).exists():
            raise FileNotFoundError(
                f"PDF not found: {self.pdf_path}"
            )

        self.doc_hash = document_hash(
            self.pdf_path
        )

        self.paths = cache_paths(
            self.doc_hash
        )

        self.index = None
        self.chunks: List[RAGChunk] = []

        self._load_or_build()

    # --------------------------------------------------------
    # LOAD / BUILD
    # --------------------------------------------------------

    def _load_or_build(self):

        if (
            self.paths["index"].exists()
            and self.paths["chunks"].exists()
            and self.paths["manifest"].exists()
        ):

            try:

                self.index = faiss.read_index(
                    str(self.paths["index"])
                )

                with open(
                    self.paths["chunks"],
                    "rb",
                ) as f:
                    self.chunks = pickle.load(f)

                with open(
                    self.paths["manifest"],
                    "r",
                    encoding="utf-8",
                ) as f:
                    manifest = json.load(f)

                if manifest.get("document_hash") == self.doc_hash:

                    print(
                        f"[QueryPilot RAG] "
                        f"Loaded cached index with "
                        f"{len(self.chunks)} chunks."
                    )

                    return

            except Exception as exc:

                print(
                    f"[QueryPilot RAG] "
                    f"Cache load failed: {exc}"
                )

        self._build()

    # --------------------------------------------------------
    # BUILD INDEX
    # --------------------------------------------------------

    def _build(self):

        print(
            "[QueryPilot RAG] "
            "Building vector index..."
        )

        self.chunks = build_chunks(
            self.pdf_path
        )

        if not self.chunks:
            raise ValueError(
                "No readable text was extracted from the PDF."
            )

        documents = [
            chunk.text
            for chunk in self.chunks
        ]

        model = get_embedding_model()

        print(
            f"[QueryPilot RAG] "
            f"Embedding {len(documents)} chunks..."
        )

        embeddings = model.encode(
            documents,
            batch_size=2,
            show_progress_bar=False,
            convert_to_numpy=True,
            device="cpu",
        )

        embeddings = np.asarray(
            embeddings,
            dtype="float32",
        )

        # Normalize for cosine similarity.
        faiss.normalize_L2(embeddings)

        dimension = embeddings.shape[1]

        self.index = faiss.IndexFlatIP(
            dimension
        )

        self.index.add(embeddings)

        faiss.write_index(
            self.index,
            str(self.paths["index"]),
        )

        with open(
            self.paths["chunks"],
            "wb",
        ) as f:
            pickle.dump(
                self.chunks,
                f,
            )

        manifest = {
            "document_hash": self.doc_hash,
            "source": Path(self.pdf_path).name,
            "chunk_count": len(self.chunks),
            "embedding_model": EMBEDDING_MODEL,
            "reranker_model": RERANKER_MODEL,
        }

        with open(
            self.paths["manifest"],
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(
                manifest,
                f,
                indent=2,
            )

        print(
            f"[QueryPilot RAG] "
            f"Vector index created with "
            f"{len(self.chunks)} chunks."
        )

    # --------------------------------------------------------
    # DENSE RETRIEVAL
    # --------------------------------------------------------

    def _dense_retrieve(
        self,
        query: str,
        retrieval_k: int,
    ):

        model = get_embedding_model()

        embedding = model.encode(
            [query],
            batch_size=1,
            show_progress_bar=False,
            convert_to_numpy=True,
            device="cpu",
        )

        embedding = np.asarray(
            embedding,
            dtype="float32",
        )

        faiss.normalize_L2(
            embedding
        )

        scores, indices = self.index.search(
            embedding,
            min(
                retrieval_k,
                len(self.chunks),
            ),
        )

        results = []

        for score, index in zip(
            scores[0],
            indices[0],
        ):

            if index < 0:
                continue

            chunk = self.chunks[index]

            results.append(
                {
                    "chunk": chunk,
                    "dense_score": float(score),
                }
            )

        return results

    # --------------------------------------------------------
    # CROSS ENCODER RERANKING
    # --------------------------------------------------------

    def _rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        final_k: int,
    ):

        if not candidates:
            return []

        reranker = get_reranker_model()

        pairs = [
            (
                query,
                candidate["chunk"].text,
            )
            for candidate in candidates
        ]

        scores = reranker.predict(
            pairs,
            show_progress_bar=False,
        )

        for candidate, score in zip(
            candidates,
            scores,
        ):
            candidate["rerank_score"] = float(
                score
            )

        candidates.sort(
            key=lambda item: item["rerank_score"],
            reverse=True,
        )

        return candidates[:final_k]

    # --------------------------------------------------------
    # PUBLIC RETRIEVAL
    # --------------------------------------------------------

    def retrieve(
        self,
        query: str,
        retrieval_k: int = RETRIEVAL_TOP_K,
        final_k: int = FINAL_TOP_K,
    ):

        if not query.strip():
            return []

        dense_results = self._dense_retrieve(
            query,
            retrieval_k,
        )

        return self._rerank(
            query,
            dense_results,
            final_k,
        )

    # --------------------------------------------------------
    # CONTEXT BUILDING
    # --------------------------------------------------------

    def build_context(
        self,
        results: List[Dict[str, Any]],
    ) -> str:

        if not results:
            return ""

        context_parts = []

        for rank, result in enumerate(
            results,
            start=1,
        ):

            chunk = result["chunk"]

            context_parts.append(
                f"""
[Passage {rank}]
[Page {chunk.page_number}]
Source: {chunk.source}

{chunk.text}
""".strip()
            )

        return "\n\n".join(
            context_parts
        )

    # --------------------------------------------------------
    # SOURCES
    # --------------------------------------------------------

    def get_sources(
        self,
        results: List[Dict[str, Any]],
    ) -> List[int]:

        pages = []

        for result in results:

            page = result["chunk"].page_number

            if page not in pages:
                pages.append(page)

        return pages

    # --------------------------------------------------------
    # STATS
    # --------------------------------------------------------

    def stats(self):

        return {
            "document": Path(
                self.pdf_path
            ).name,
            "chunks": len(self.chunks),
            "embedding_model": EMBEDDING_MODEL,
            "reranker_model": RERANKER_MODEL,
            "retrieval_top_k": RETRIEVAL_TOP_K,
            "final_top_k": FINAL_TOP_K,
        }