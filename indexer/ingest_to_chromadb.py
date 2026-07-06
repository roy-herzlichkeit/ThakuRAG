"""
ingest_to_chromadb.py
======================
End-to-end example: chunk Tagore's corpus → embed → ingest into ChromaDB.
Run after semantic_chunker.py is in the same directory.

Usage:
    python ingest_to_chromadb.py
"""

from pathlib import Path
import sys

import os
import chromadb
from chromadb.config import Settings
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from indexer.semantic_chunker import TagoreSemanticChunker, ASSETS_DIR, EMBED_MODEL_NAME

# ---------------------------------------------------------------------------
# 1. Chunk the corpus
# ---------------------------------------------------------------------------

load_dotenv()

chunker = TagoreSemanticChunker()
documents = chunker.chunk_corpus(assets_dir=ASSETS_DIR)

print(f"\n✓ {len(documents)} chunks ready for ingestion.")

# ---------------------------------------------------------------------------
# 2. Create embedding function (same model used for chunking)
# ---------------------------------------------------------------------------

embedding_fn = HuggingFaceEmbeddings(
    model_name=EMBED_MODEL_NAME,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)

# ---------------------------------------------------------------------------
# 3. Ingest into ChromaDB (persistent local store)
# ---------------------------------------------------------------------------

default_chroma_dir = str(Path(__file__).parent.parent / "chroma_db")
CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_db")
vector_store = Chroma.from_documents(
    documents=documents,
    embedding=embedding_fn,
    collection_name="tagore_corpus",
    persist_directory=CHROMA_DIR,
    collection_metadata={"hnsw:space": "cosine"},
)

print(f"✓ Ingested {len(documents)} chunks into ChromaDB at '{CHROMA_DIR}'.")

# ---------------------------------------------------------------------------
# 4. Smoke-test retrieval
# ---------------------------------------------------------------------------

retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4},
)

test_queries = [
    "What does Tagore say about the soul's relationship with the infinite?",
    "How does nationalism destroy individual freedom?",
    "The lamp of meeting in the evening of life",
]

print("\n--- Retrieval smoke test ---")
for query in test_queries:
    results = retriever.invoke(query)
    top = results[0]
    print(f"\nQuery : {query}")
    print(f"  Top match : [{top.metadata['chunk_id']}] "
          f"{top.metadata['book_title']} / {top.metadata['section_title'] or '—'}")
    print(f"  Preview   : {top.page_content[:150].replace(chr(10), ' ')}…")

print("\n✓ ChromaDB ingestion and retrieval verified.")
