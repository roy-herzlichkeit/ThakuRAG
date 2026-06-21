"""
retriever.py
============
Production-quality semantic retriever for the Tagore RAG system.

Architecture
------------
Wraps a persisted ChromaDB collection with a clean Retriever interface that:

  1. Loads the same embedding model used at index time (all-MiniLM-L6-v2),
     ensuring query vectors live in the same space as stored document vectors.

  2. Performs cosine-similarity search via LangChain's Chroma wrapper, which
     handles query embedding → ANN lookup → Document hydration in one call.

  3. Post-processes results with near-duplicate deduplication: chunks whose
     content similarity exceeds a configurable threshold (default 0.97) are
     collapsed to the highest-scoring representative. This prevents a query
     from returning the same passage twice under slightly different phrasings
     — a common failure mode when paragraph-merging creates overlapping text.

  4. Returns fully-hydrated LangChain Document objects with all metadata
     preserved (source_file, book_title, section_title, chunk_id), ready
     for direct use in an LLM context-assembly step.

Deduplication strategy
----------------------
After retrieving k * DEDUP_OVERSAMPLE candidates, we embed their content and
compute pairwise cosine similarity. We then greedily select chunks that are
sufficiently dissimilar from all already-selected chunks (a "maximal marginal
coverage" pass), stopping once we have k results. This is O(n²) in the
candidate set but n is small (≤ 20 by default) so it is negligible.

Author  : SW Engineer, Visa (RAG Learning Track)
Python  : 3.10+
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv

import numpy as np
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# Configuration constants
# ---------------------------------------------------------------------------

load_dotenv()

# Must match the model used in semantic_chunker.py / ingest_to_chromadb.py.
# Changing this without re-indexing will produce garbage retrieval results.
EMBED_MODEL_NAME: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

# Path to the persisted ChromaDB directory (relative to project root).
default_chroma_dir = str(Path(__file__).parent.parent / "chroma_db")
CHROMA_DIR: str = os.getenv("CHROMA_DIR", default_chroma_dir)

# Collection name written by ingest_to_chromadb.py.
COLLECTION_NAME: str = "tagore_corpus"

# When deduplicating, fetch this many extra candidates before pruning to k.
# Higher values give deduplication more candidates to choose from but increase
# embedding computation time linearly.
DEDUP_OVERSAMPLE: int = 3

# Cosine-similarity threshold above which two chunks are considered
# near-duplicates. 0.97 is intentionally strict — only catch near-verbatim
# repetitions, not thematically similar but distinct passages.
DEDUP_SIMILARITY_THRESHOLD: float = 0.97

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("TagoreRetriever")


# ---------------------------------------------------------------------------
# Retriever
# ---------------------------------------------------------------------------

class Retriever:
    """
    Semantic retriever over the Tagore ChromaDB corpus.

    Parameters
    ----------
    chroma_dir : str
        Path to the persisted ChromaDB directory.
    collection_name : str
        Name of the ChromaDB collection to query.
    embed_model : str
        HuggingFace model name for embeddings. Must match the model used
        during indexing.
    dedup_threshold : float
        Cosine similarity above which two chunks are treated as duplicates.
        Set to 1.0 to disable deduplication entirely.
    device : str
        Torch device for the embedding model ("cpu", "cuda", "mps").

    Example
    -------
    >>> retriever = Retriever()
    >>> docs = retriever.search("What does Tagore say about the soul?", k=5)
    >>> for doc in docs:
    ...     print(doc.metadata["chunk_id"], doc.page_content[:80])
    """

    def __init__(
        self,
        chroma_dir: str = CHROMA_DIR,
        collection_name: str = COLLECTION_NAME,
        embed_model: str = EMBED_MODEL_NAME,
        dedup_threshold: float = DEDUP_SIMILARITY_THRESHOLD,
        device: str = "cpu",
    ) -> None:
        self._dedup_threshold = dedup_threshold
        self._embed_model_name = embed_model

        logger.info("Initialising embeddings: %s (device=%s)", embed_model, device)
        self._embeddings = HuggingFaceEmbeddings(
            model_name=embed_model,
            model_kwargs={"device": device},
            encode_kwargs={"normalize_embeddings": True},
        )

        logger.info("Loading ChromaDB from: %s (collection=%s)", chroma_dir, collection_name)
        self._vectorstore = Chroma(
            collection_name=collection_name,
            embedding_function=self._embeddings,
            persist_directory=chroma_dir,
            collection_metadata={"hnsw:space": "cosine"},
        )

        count = self._vectorstore._collection.count()
        logger.info("ChromaDB ready — %d chunks indexed.", count)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def search(
        self,
        query: str,
        k: int = 5,
        filter: Optional[dict] = None,
    ) -> list[Document]:
        """
        Retrieve the *k* most semantically relevant chunks for *query*.

        Parameters
        ----------
        query : str
            Natural-language question or search phrase.
        k : int
            Number of chunks to return after deduplication.
        filter : dict | None
            Optional ChromaDB metadata filter, e.g.
            ``{"book_title": "Gitanjali"}`` to restrict search to one book.
            Supports any field present in the chunk metadata.

        Returns
        -------
        list[Document]
            Up to *k* LangChain Documents, ordered by relevance (highest
            first), with metadata fully preserved.
        """
        if not query.strip():
            logger.warning("search() called with empty query — returning [].")
            return []

        # Fetch more candidates than needed so deduplication has room to work.
        fetch_k = min(k * DEDUP_OVERSAMPLE, self._vectorstore._collection.count())
        fetch_k = max(fetch_k, k)  # never fetch fewer than requested

        logger.info(
            "Searching for %d candidates (target k=%d) | query: %r",
            fetch_k,
            k,
            query[:120],
        )

        raw_docs = self._similarity_search(query, fetch_k, filter)

        if not raw_docs:
            logger.warning("No results returned from ChromaDB.")
            return []

        logger.debug("Raw candidates: %d", len(raw_docs))

        deduped = self._deduplicate(raw_docs, k)

        logger.info(
            "Returning %d chunks after deduplication (dropped %d near-duplicates).",
            len(deduped),
            len(raw_docs) - len(deduped),
        )

        self._log_results(deduped)
        return deduped

    def search_by_book(
        self,
        query: str,
        book_title: str,
        k: int = 5,
    ) -> list[Document]:
        """
        Convenience wrapper: restrict search to a single book.

        Parameters
        ----------
        query : str
            Natural-language search phrase.
        book_title : str
            Exact book title as stored in metadata (e.g. "Gitanjali").
        k : int
            Number of results to return.
        """
        return self.search(query, k=k, filter={"book_title": book_title})

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _similarity_search(
        self,
        query: str,
        k: int,
        filter: Optional[dict],
    ) -> list[Document]:
        """
        Delegate to LangChain Chroma's similarity_search.
        Wraps in try/except so a malformed filter doesn't crash the caller.
        """
        try:
            return self._vectorstore.similarity_search(
                query=query,
                k=k,
                filter=filter,
            )
        except Exception as exc:
            logger.error("ChromaDB similarity_search failed: %s", exc, exc_info=True)
            return []

    def _deduplicate(
        self,
        docs: list[Document],
        k: int,
    ) -> list[Document]:
        """
        Greedy near-duplicate removal using pairwise cosine similarity.

        Algorithm
        ---------
        1. Embed all candidate chunk texts in a single batched call.
        2. Compute the full pairwise cosine-similarity matrix.
        3. Walk documents in relevance order (ChromaDB already returns them
           ranked); greedily accept a document if its similarity to every
           already-accepted document is below the threshold.
        4. Stop once k documents are accepted or the candidate list is
           exhausted.

        Why greedy rather than clustering?
        -----------------------------------
        The candidate set is small (≤ k * DEDUP_OVERSAMPLE ≤ 20), so the
        O(n²) greedy pass is effectively free. Clustering would add complexity
        without measurable quality benefit at this scale.
        """
        if len(docs) <= 1:
            return docs[:k]

        texts = [doc.page_content for doc in docs]

        # Embed all candidates in one batch — much faster than one-by-one.
        try:
            vectors = np.array(
                self._embeddings.embed_documents(texts),
                dtype=np.float32,
            )
        except Exception as exc:
            logger.warning(
                "Deduplication embedding failed (%s); skipping dedup.", exc
            )
            return docs[:k]

        # Pairwise cosine similarity matrix  (n × n)
        sim_matrix: np.ndarray = cosine_similarity(vectors)

        selected_indices: list[int] = []

        for idx in range(len(docs)):
            if len(selected_indices) >= k:
                break

            # Accept this document if it is sufficiently different from all
            # already-selected documents.
            is_duplicate = any(
                sim_matrix[idx, sel] >= self._dedup_threshold
                for sel in selected_indices
            )

            if not is_duplicate:
                selected_indices.append(idx)

        return [docs[i] for i in selected_indices]

    @staticmethod
    def _log_results(docs: list[Document]) -> None:
        """Log a compact summary of returned chunks."""
        logger.info("─" * 60)
        for rank, doc in enumerate(docs, start=1):
            meta = doc.metadata
            preview = doc.page_content[:100].replace("\n", " ")
            logger.info(
                "[%d] %-22s | %-20s | section: %-25s | %s…",
                rank,
                meta.get("chunk_id", "—"),
                meta.get("book_title", "—"),
                (meta.get("section_title") or "—")[:25],
                preview,
            )
        logger.info("─" * 60)


# ---------------------------------------------------------------------------
# Module-level convenience function
# ---------------------------------------------------------------------------

def build_retriever(
    chroma_dir: str = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
    embed_model: str = EMBED_MODEL_NAME,
    dedup_threshold: float = DEDUP_SIMILARITY_THRESHOLD,
    device: str = "cpu",
) -> Retriever:
    """
    Factory function — preferred entry point for application code.

    Returns a fully initialised Retriever ready for querying.
    Separating construction from the class makes it easy to swap
    implementations (e.g. a mock retriever in tests) without changing
    call sites.

    Example
    -------
    >>> from rag.retriever import build_retriever
    >>> retriever = build_retriever()
    >>> docs = retriever.search("the infinite and the finite")
    """
    return Retriever(
        chroma_dir=chroma_dir,
        collection_name=collection_name,
        embed_model=embed_model,
        dedup_threshold=dedup_threshold,
        device=device,
    )


# ---------------------------------------------------------------------------
# CLI smoke test  (python -m rag.retriever)
# ---------------------------------------------------------------------------

def _smoke_test() -> None:
    """
    Quick interactive smoke test — run directly to validate the pipeline.
    Not a substitute for a proper test suite.
    """
    retriever = build_retriever()

    test_queries = [
        ("General",  "What does Tagore say about the soul's union with the infinite?"),
        ("Gitanjali", "the lamp of love in the darkness of night"),
        ("Nationalism", "how the nation machine destroys the human spirit"),
        ("Sadhana",  "the realisation of life through nature and beauty"),
        ("Filter",   "letters from Bengal describing daily life"),  # will filter by book
    ]

    print("\n" + "=" * 70)
    print("TAGORE RAG — RETRIEVER SMOKE TEST")
    print("=" * 70)

    for label, query in test_queries:
        print(f"\n[{label}] Query: {query!r}")
        print("-" * 70)

        if label == "Filter":
            docs = retriever.search_by_book(query, book_title="Glimpses Of Bengal", k=3)
        else:
            docs = retriever.search(query, k=4)

        if not docs:
            print("  (no results)")
            continue

        for i, doc in enumerate(docs, 1):
            m = doc.metadata
            print(
                f"  {i}. [{m.get('chunk_id')}] "
                f"{m.get('book_title')} / {m.get('section_title') or '—'}"
            )
            print(f"     {doc.page_content[:180].replace(chr(10), ' ')}…")

    print("\n" + "=" * 70)
    print("Smoke test complete.")


if __name__ == "__main__":
    _smoke_test()
