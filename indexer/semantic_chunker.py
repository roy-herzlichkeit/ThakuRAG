"""
semantic_chunker.py
====================
Production-quality semantic chunking pipeline for Rabindranath Tagore's corpus.

Chunking Strategy (Hierarchical):
----------------------------------
1. STRUCTURAL DETECTION (highest priority)
   - Detect Gutenberg-style headers: chapter titles, poem numbers, section headings,
     Roman numerals, part markers. These are the "natural seams" the author intended.

2. PARAGRAPH-GROUP MERGING
   - Within each structural section, greedily group paragraphs until the target
     word-count window (300–1000 words) is reached. This keeps argumentative or
     narrative units intact.

3. SEMANTIC SIMILARITY BREAKPOINTS (fallback for oversized sections)
   - When a section exceeds 1000 words with no sub-structure, compute sentence
     embeddings (all-MiniLM-L6-v2) and measure cosine similarity between adjacent
     sentences. Valleys in the similarity curve signal topic shifts — safe cut points.

4. MERGE / SPLIT GUARDRAILS
   - Chunks < MIN_WORDS are merged with their neighbour.
   - Chunks > MAX_WORDS that survived all above layers are force-split at the nearest
     sentence boundary past the midpoint.

Why this matters for Tagore:
  - Gitanjali: each numbered poem is a complete devotional unit — must never be split.
  - Nationalism / Sadhana: long essays with structured arguments — paragraph groups
    preserve the argumentative arc.
  - Philosophical prose: semantic similarity catches quiet topic transitions that have
    no heading markers.

Author  : SW Engineer, Visa (RAG Learning Track)
Python  : 3.10+
"""

from __future__ import annotations

import os
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv

import numpy as np
from langchain_core.documents import Document
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

load_dotenv()

ASSETS_DIR = Path("./assets")
MIN_WORDS = 300          # merge chunks smaller than this
MAX_WORDS = 1000         # split chunks larger than this
SIMILARITY_PERCENTILE = 20   # bottom N-th percentile of similarity = breakpoint
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"  # fast, good quality for semantic similarity

# ---------------------------------------------------------------------------
# Logging Setup
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("TagoreChunker")

# ---------------------------------------------------------------------------
# Structural pattern detection
# ---------------------------------------------------------------------------

# Ordered from most-specific to least-specific so we don't double-match.
HEADING_PATTERNS: list[re.Pattern] = [
    # "CHAPTER I", "CHAPTER 1", "CHAPTER ONE"
    re.compile(
        r"^(CHAPTER\s+(?:[IVXLCDM]+|\d+|[A-Z]+)(?:\s*[.:\-–]\s*.+)?)$",
        re.IGNORECASE | re.MULTILINE,
    ),
    # "PART ONE", "PART I", "PART 1"
    re.compile(
        r"^(PART\s+(?:[IVXLCDM]+|\d+|[A-Z]+)(?:\s*[.:\-–]\s*.+)?)$",
        re.IGNORECASE | re.MULTILINE,
    ),
    # "SECTION III" or "SECTION 3"
    re.compile(
        r"^(SECTION\s+(?:[IVXLCDM]+|\d+)(?:\s*[.:\-–]\s*.+)?)$",
        re.IGNORECASE | re.MULTILINE,
    ),
    # Standalone Roman numeral headings: "I", "II", "IV.", "XII." on their own line.
    # Dot is optional — Gitanjali uses bare "II", "III" with no punctuation.
    # The negative lookahead prevents matching short common words like "I" mid-sentence
    # by requiring the line contains ONLY the numeral (fullmatch enforced in detector).
    re.compile(
        r"^([IVXLCDM]{1,7}\.?)$",
        re.MULTILINE,
    ),
    # Poem numbers: "1.", "42.", bare "1" or "42" on their own line (Gitanjali style)
    re.compile(
        r"^(\d{1,3}\.?)$",
        re.MULTILINE,
    ),
    # All-caps lines of 4–80 chars (e.g. "THE SUNSET OF THE CENTURY")
    re.compile(
        r"^([A-Z][A-Z\s,'\-]{3,78}[A-Z])$",
        re.MULTILINE,
    ),
]

GUTENBERG_NOISE: list[re.Pattern] = [
    # Strip everything from the top of the file UP TO AND INCLUDING the
    # "*** START OF THE PROJECT GUTENBERG EBOOK … ***" marker line.
    # The actual book content begins on the line after that marker.
    re.compile(
        r"^.*?\*{3}\s*START OF (?:THE |THIS )?PROJECT GUTENBERG[^\n]*\n",
        re.DOTALL | re.IGNORECASE,
    ),
    # Strip everything FROM the "*** END OF … ***" marker to end of file.
    re.compile(
        r"\*{3}\s*END OF (?:THE |THIS )?PROJECT GUTENBERG[^\n]*.*$",
        re.DOTALL | re.IGNORECASE,
    ),
    # Produced-by credit lines
    re.compile(r"^Produced by[^\n]*\n", re.MULTILINE | re.IGNORECASE),
    # Illustration tags
    re.compile(r"^\[Illustration[^\n]*\]\n?", re.MULTILINE | re.IGNORECASE),
]


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class RawSection:
    """A segment of text with an optional heading, prior to chunk sizing."""
    heading: Optional[str]
    body: str

    def word_count(self) -> int:
        return len(self.body.split())


@dataclass
class ChunkCandidate:
    """A sized text chunk before LangChain Document wrapping."""
    text: str
    section_title: Optional[str]
    chunk_index: int = 0

    def word_count(self) -> int:
        return len(self.text.split())


# ---------------------------------------------------------------------------
# Text pre-processing
# ---------------------------------------------------------------------------

def load_text(path: Path) -> str:
    """Load a UTF-8 text file, stripping Gutenberg boilerplate."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    for pattern in GUTENBERG_NOISE:
        raw = pattern.sub("", raw)
    # Normalise Windows line endings, collapse excessive blank lines
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")
    raw = re.sub(r"\n{4,}", "\n\n\n", raw)
    return raw.strip()


def book_title_from_filename(path: Path) -> str:
    """Convert 'gitanjali.txt' → 'Gitanjali'."""
    stem = path.stem.replace("_", " ").replace("-", " ")
    return stem.title()


# ---------------------------------------------------------------------------
# Layer 1 – Structural section detection
# ---------------------------------------------------------------------------

def detect_structural_sections(text: str) -> list[RawSection]:
    """
    Split *text* into RawSections using heading patterns.

    Strategy:
    - Walk through lines; when a heading pattern matches a line, start a new section.
    - Non-heading lines accumulate into the current section's body.
    - Returns a list of (heading, body) pairs preserving document order.
    """
    lines = text.splitlines()
    sections: list[RawSection] = []
    current_heading: Optional[str] = None
    current_body_lines: list[str] = []

    def _flush():
        body = "\n".join(current_body_lines).strip()
        if body:
            sections.append(RawSection(heading=current_heading, body=body))

    for line in lines:
        stripped = line.strip()
        matched_heading: Optional[str] = None

        for pattern in HEADING_PATTERNS:
            m = pattern.fullmatch(stripped)
            if m:
                matched_heading = m.group(1).strip()
                break

        if matched_heading:
            _flush()
            current_heading = matched_heading
            current_body_lines = []
        else:
            current_body_lines.append(line)

    _flush()

    if not sections:
        # No structure detected — treat entire text as one section
        sections = [RawSection(heading=None, body=text)]

    logger.debug("Detected %d structural sections.", len(sections))
    return sections


# ---------------------------------------------------------------------------
# Layer 2 – Paragraph-group merging within sections
# ---------------------------------------------------------------------------

def split_into_paragraphs(text: str) -> list[str]:
    """Split text on blank lines, return non-empty paragraph strings."""
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def merge_paragraphs_to_chunks(
    paragraphs: list[str],
    min_words: int = MIN_WORDS,
    max_words: int = MAX_WORDS,
) -> list[str]:
    """
    Greedily accumulate paragraphs until the chunk reaches *min_words*.
    Never exceed *max_words* (unless a single paragraph is already over limit —
    that will be handled by the semantic splitter in Layer 3).

    Returns a list of chunk text strings.
    """
    chunks: list[str] = []
    bucket: list[str] = []
    bucket_words = 0

    for para in paragraphs:
        para_words = len(para.split())

        if bucket_words + para_words > max_words and bucket_words >= min_words:
            # Current bucket is full — flush before adding this paragraph
            chunks.append("\n\n".join(bucket))
            bucket = [para]
            bucket_words = para_words
        else:
            bucket.append(para)
            bucket_words += para_words

    if bucket:
        chunks.append("\n\n".join(bucket))

    return chunks


# ---------------------------------------------------------------------------
# Layer 3 – Semantic similarity breakpoints (oversized section fallback)
# ---------------------------------------------------------------------------

class SemanticSplitter:
    """
    Uses sentence embeddings + cosine-similarity valleys to find topic-shift
    breakpoints inside text that has no structural sub-divisions.

    This is intentionally a *fallback* — structural boundaries always win.
    """

    def __init__(self, model_name: str = EMBED_MODEL_NAME):
        logger.info("Loading sentence embedding model: %s", model_name)
        self._model = SentenceTransformer(model_name)

    def split(
        self,
        text: str,
        min_words: int = MIN_WORDS,
        max_words: int = MAX_WORDS,
        percentile: int = SIMILARITY_PERCENTILE,
    ) -> list[str]:
        """
        Split *text* at semantic valleys.

        Algorithm:
        1. Sentence-tokenise the text.
        2. Embed every sentence.
        3. Compute cosine similarity between adjacent sentence pairs.
        4. Identify the bottom *percentile* of similarity scores as break candidates.
        5. Walk forward, collecting sentences; cut at the first break candidate
           after *min_words* words have been accumulated.
        """
        sentences = self._tokenise_sentences(text)
        if len(sentences) <= 1:
            return [text]

        embeddings = self._model.encode(sentences, show_progress_bar=False)

        # Pairwise similarity between consecutive sentences
        sims: list[float] = [
            float(cosine_similarity([embeddings[i]], [embeddings[i + 1]])[0][0])
            for i in range(len(embeddings) - 1)
        ]

        threshold = float(np.percentile(sims, percentile))
        break_indices: set[int] = {
            i for i, s in enumerate(sims) if s < threshold
        }

        chunks: list[str] = []
        bucket: list[str] = []
        bucket_words = 0

        for idx, sent in enumerate(sentences):
            sent_words = len(sent.split())
            bucket.append(sent)
            bucket_words += sent_words

            # Cut after a break point IF we have enough words already
            is_break = idx in break_indices
            if is_break and bucket_words >= min_words:
                chunks.append(" ".join(bucket))
                bucket = []
                bucket_words = 0

        if bucket:
            chunks.append(" ".join(bucket))

        return chunks

    @staticmethod
    def _tokenise_sentences(text: str) -> list[str]:
        """
        Lightweight sentence tokeniser using punctuation heuristics.
        Avoids NLTK dependency for portability; sufficient for literary prose.
        """
        # Split on sentence-ending punctuation followed by whitespace + capital
        raw = re.split(r"(?<=[.!?])\s+(?=[A-Z\"\'])", text)
        return [s.strip() for s in raw if s.strip()]


# ---------------------------------------------------------------------------
# Layer 4 – Merge small / force-split large chunks
# ---------------------------------------------------------------------------

def merge_small_chunks(
    chunks: list[ChunkCandidate], min_words: int = MIN_WORDS
) -> list[ChunkCandidate]:
    """
    Merge any chunk below *min_words* into its preceding neighbour.
    If it's the first chunk, merge forward into the next.
    Preserves the section_title of the absorbing chunk.
    """
    if not chunks:
        return chunks

    merged: list[ChunkCandidate] = [chunks[0]]
    for chunk in chunks[1:]:
        if chunk.word_count() < min_words:
            prev = merged[-1]
            merged[-1] = ChunkCandidate(
                text=prev.text + "\n\n" + chunk.text,
                section_title=prev.section_title,
            )
        else:
            merged.append(chunk)

    # Edge case: first chunk is still tiny after loop
    if len(merged) >= 2 and merged[0].word_count() < min_words:
        merged[1] = ChunkCandidate(
            text=merged[0].text + "\n\n" + merged[1].text,
            section_title=merged[1].section_title,
        )
        merged = merged[1:]

    return merged


def force_split_large_chunk(
    chunk: ChunkCandidate,
    max_words: int = MAX_WORDS,
    splitter: Optional[SemanticSplitter] = None,
) -> list[ChunkCandidate]:
    """
    If a chunk still exceeds *max_words*, split it.
    Preference order:
      1. Semantic splitter (if provided).
      2. Midpoint sentence-boundary split (deterministic fallback).
    """
    if chunk.word_count() <= max_words:
        return [chunk]

    if splitter is not None:
        sub_texts = splitter.split(chunk.text)
        if len(sub_texts) > 1:
            return [
                ChunkCandidate(text=t, section_title=chunk.section_title)
                for t in sub_texts
                if t.strip()
            ]

    # Deterministic midpoint split on sentence boundary
    sentences = re.split(r"(?<=[.!?])\s+", chunk.text)
    mid = len(sentences) // 2
    part_a = " ".join(sentences[:mid]).strip()
    part_b = " ".join(sentences[mid:]).strip()
    result = []
    if part_a:
        result.append(ChunkCandidate(text=part_a, section_title=chunk.section_title))
    if part_b:
        result.append(ChunkCandidate(text=part_b, section_title=chunk.section_title))
    return result if result else [chunk]


# ---------------------------------------------------------------------------
# Main chunking orchestrator
# ---------------------------------------------------------------------------

class TagoreSemanticChunker:
    """
    End-to-end semantic chunking pipeline for Tagore's literary corpus.

    Usage
    -----
    chunker = TagoreSemanticChunker()
    documents = chunker.chunk_corpus(assets_dir=Path("./assets"))
    # → list[langchain_core.documents.Document]  ready for embedding + ChromaDB
    """

    def __init__(
        self,
        min_words: int = MIN_WORDS,
        max_words: int = MAX_WORDS,
        embed_model: str = EMBED_MODEL_NAME,
    ):
        self.min_words = min_words
        self.max_words = max_words
        self._splitter = SemanticSplitter(embed_model)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def chunk_corpus(self, assets_dir: Path = ASSETS_DIR) -> list[Document]:
        """
        Load every .txt file from *assets_dir* and return a flat list of
        LangChain Documents with rich metadata.
        """
        txt_files = sorted(assets_dir.glob("*.txt"))
        if not txt_files:
            logger.warning("No .txt files found in %s", assets_dir)
            return []

        all_docs: list[Document] = []
        for path in txt_files:
            logger.info("Processing file: %s", path.name)
            docs = self._chunk_file(path)
            all_docs.extend(docs)
            logger.info(
                "  → %d chunks generated from '%s'", len(docs), path.name
            )

        self._log_statistics(all_docs)
        return all_docs

    # ------------------------------------------------------------------
    # Per-file pipeline
    # ------------------------------------------------------------------

    def _chunk_file(self, path: Path) -> list[Document]:
        """Full pipeline for a single .txt file."""
        text = load_text(path)
        source_file = path.name
        book_title = book_title_from_filename(path)

        # Layer 1 — structural sections
        sections = detect_structural_sections(text)

        # Layer 2 — paragraph merging within each section
        raw_candidates: list[ChunkCandidate] = []
        for section in sections:
            candidates = self._section_to_candidates(section)
            raw_candidates.extend(candidates)

        # Layer 3 — semantic split for oversized survivors
        sized_candidates: list[ChunkCandidate] = []
        for candidate in raw_candidates:
            if candidate.word_count() > self.max_words:
                logger.debug(
                    "Semantic-splitting oversized chunk (%d words) in section '%s'",
                    candidate.word_count(),
                    candidate.section_title or "—",
                )
                splits = force_split_large_chunk(
                    candidate, self.max_words, self._splitter
                )
                sized_candidates.extend(splits)
            else:
                sized_candidates.append(candidate)

        # Layer 4 — merge small chunks
        final_candidates = merge_small_chunks(sized_candidates, self.min_words)

        # Assign sequential chunk IDs and wrap in LangChain Documents
        documents: list[Document] = []
        for idx, candidate in enumerate(final_candidates):
            chunk_id = f"{path.stem}_{idx:04d}"
            doc = Document(
                page_content=candidate.text,
                metadata={
                    "chunk_id": chunk_id,
                    "source_file": source_file,
                    "book_title": book_title,
                    "section_title": candidate.section_title or "",
                    "word_count": candidate.word_count(),
                },
            )
            documents.append(doc)

        return documents

    def _section_to_candidates(self, section: RawSection) -> list[ChunkCandidate]:
        """
        Convert one RawSection into a list of ChunkCandidates using
        paragraph-group merging (Layer 2).
        """
        paragraphs = split_into_paragraphs(section.body)
        if not paragraphs:
            return []

        chunk_texts = merge_paragraphs_to_chunks(
            paragraphs, self.min_words, self.max_words
        )
        return [
            ChunkCandidate(text=t, section_title=section.heading)
            for t in chunk_texts
            if t.strip()
        ]

    # ------------------------------------------------------------------
    # Logging / statistics
    # ------------------------------------------------------------------

    @staticmethod
    def _log_statistics(docs: list[Document]) -> None:
        if not docs:
            logger.info("No documents produced.")
            return

        word_counts = [d.metadata["word_count"] for d in docs]
        total = sum(word_counts)
        avg = total / len(word_counts)
        files = {d.metadata["source_file"] for d in docs}

        logger.info("=" * 60)
        logger.info("CHUNKING COMPLETE")
        logger.info("  Files processed   : %d", len(files))
        logger.info("  Total chunks      : %d", len(docs))
        logger.info("  Total words       : %d", total)
        logger.info("  Avg chunk size    : %.1f words", avg)
        logger.info("  Min chunk size    : %d words", min(word_counts))
        logger.info("  Max chunk size    : %d words", max(word_counts))
        logger.info("=" * 60)

        # Per-file breakdown
        from collections import defaultdict
        per_file: dict[str, list[int]] = defaultdict(list)
        for d in docs:
            per_file[d.metadata["source_file"]].append(d.metadata["word_count"])
        for fname, wcs in sorted(per_file.items()):
            logger.info(
                "  %-30s → %3d chunks, avg %5.0f words",
                fname,
                len(wcs),
                sum(wcs) / len(wcs),
            )


# ---------------------------------------------------------------------------
# CLI entry point  (python semantic_chunker.py)
# ---------------------------------------------------------------------------

def main() -> list[Document]:
    chunker = TagoreSemanticChunker(
        min_words=MIN_WORDS,
        max_words=MAX_WORDS,
        embed_model=EMBED_MODEL_NAME,
    )
    documents = chunker.chunk_corpus(assets_dir=ASSETS_DIR)

    # Quick sanity preview of the first 3 chunks
    logger.info("\n--- First 3 chunk previews ---")
    for doc in documents[:3]:
        preview = doc.page_content[:200].replace("\n", " ")
        logger.info(
            "[%s] (section: %s) %s…",
            doc.metadata["chunk_id"],
            doc.metadata["section_title"] or "—",
            preview,
        )

    return documents


if __name__ == "__main__":
    main()