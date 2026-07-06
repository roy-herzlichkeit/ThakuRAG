<div align="center">

# ঠাকুরRAG — ThakuRAG

**A production-grade Retrieval-Augmented Generation system for exploring the literary universe of Rabindranath Tagore**

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)](https://react.dev)
[![TypeScript](https://img.shields.io/badge/TypeScript-6-3178C6?logo=typescript&logoColor=white)](https://typescriptlang.org)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_Store-FF6F00)](https://www.trychroma.com)
[![DeepSeek](https://img.shields.io/badge/DeepSeek-LLM-4A90D9)](https://deepseek.com)
[![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?logo=docker&logoColor=white)](https://docker.com)
[![AWS](https://img.shields.io/badge/AWS_EC2-Deployed-FF9900?logo=amazonaws&logoColor=white)](https://aws.amazon.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

[Live Demo](https://thakurag.herzlichkeit-zero.click) · [API Docs](https://api.thakurag.herzlichkeit-zero.click/docs) · [Architecture](#architecture)

</div>

---

## What is ThakuRAG?

ThakuRAG (ঠাকুরRAG) is a full-stack AI-powered literary research assistant that lets users ask natural-language questions about the works of **Rabindranath Tagore** — the first non-European Nobel Laureate in Literature. The system retrieves relevant passages from a corpus of 10 of Tagore's works and generates grounded, citation-backed answers using a custom RAG pipeline.

The name "ঠাকুর" (Thakur) is the original Bengali form of the surname "Tagore."

### Key Capabilities

- **Ask anything about Tagore's works** — The system retrieves semantically relevant passages and generates answers grounded exclusively in the source material.
- **Automatic citation** — Every answer includes numbered `[N]` citations linking back to specific books and sections.
- **10-work corpus** — Spans poetry (Gitanjali, The Gardener, The Crescent Moon), novels (The Home and the World), essays (Nationalism, Sadhana), autobiography (My Reminiscences), letters (Glimpses of Bengal), and short stories.
- **Production-deployed** — Live on AWS EC2 with Docker, Nginx reverse proxy, and Let's Encrypt SSL.

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                        FRONTEND (React)                         │
│  React 19 · TypeScript · Tailwind CSS 4 · Framer Motion         │
│  Chat UI · Markdown rendering · Source attribution pills        │
│  Served via Nginx on EC2                                        │
└────────────────────────────┬─────────────────────────────────────┘
                             │ HTTPS (fetch)
                             ▼
┌──────────────────────────────────────────────────────────────────┐
│                     BACKEND (FastAPI)                            │
│                                                                  │
│  ┌──────────────┐    ┌──────────────┐    ┌───────────────────┐  │
│  │  API Layer   │───▶│  Retriever   │───▶│    ChromaDB       │  │
│  │  /api/v1/*   │    │  Semantic    │    │  HNSW + Cosine    │  │
│  │  Pydantic    │    │  Search +    │    │  384-dim vectors  │  │
│  │  Validation  │    │  Dedup       │    │  Persisted Volume │  │
│  └──────┬───────┘    └──────────────┘    └───────────────────┘  │
│         │                                                        │
│         │            ┌──────────────┐    ┌───────────────────┐  │
│         └───────────▶│  Generator   │───▶│  DeepSeek API     │  │
│                      │  Prompt Eng  │    │  (OpenAI-compat)  │  │
│                      │  Context Bud │    │  deepseek-chat    │  │
│                      │  Retry Logic │    └───────────────────┘  │
│                      └──────────────┘                            │
│  Dockerized · Uvicorn · Python 3.13                              │
└──────────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────────┐
│                   INDEXING PIPELINE (Offline)                    │
│                                                                  │
│  Raw .txt files ──▶ 4-Layer Semantic Chunker ──▶ ChromaDB       │
│  (10 Tagore works)  Structural → Paragraph →    Embedding:      │
│  ~1.8 MB corpus     Semantic → Guardrails       all-MiniLM-L6-v2│
└──────────────────────────────────────────────────────────────────┘
```

### Infrastructure

| Layer | Technology | Details |
|-------|-----------|---------|
| **Compute** | AWS EC2 (Ubuntu 24.04) | Single instance hosting both frontend and backend |
| **Containerization** | Docker + Docker Compose | CPU-optimized PyTorch, pre-cached embedding model |
| **Reverse Proxy** | Nginx | Serves React static files + proxies API requests |
| **SSL** | Let's Encrypt (Certbot) | Auto-renewing HTTPS certificates |
| **DNS** | AWS Route 53 | `thakurag.herzlichkeit-zero.click` (frontend) / `api.thakurag.herzlichkeit-zero.click` (backend) |
| **Persistence** | Docker Named Volume | ChromaDB data survives container restarts |

---

## Technical Deep Dive

### 1. Four-Layer Hierarchical Semantic Chunker

The chunking pipeline (`indexer/semantic_chunker.py`, 623 lines) is the most sophisticated component of ThakuRAG. It was purpose-built for Tagore's heterogeneous corpus, which spans poetry, novels, essays, and letters — each requiring different segmentation strategies.

| Layer | Strategy | Purpose |
|-------|----------|---------|
| **Layer 1 — Structural Detection** | Regex-based identification of chapters, parts, sections, Roman numerals, poem numbers, and all-caps titles | Respects the author's own organizational structure |
| **Layer 2 — Paragraph-Group Merging** | Greedy accumulation of paragraphs within a 300–1000 word window | Preserves argumentative and narrative unit integrity |
| **Layer 3 — Semantic Similarity Breakpoints** | Embeds sentences with `all-MiniLM-L6-v2`, computes adjacent cosine similarity, cuts at bottom 20th percentile valleys | Catches unlabeled topic transitions in long prose sections |
| **Layer 4 — Merge/Split Guardrails** | Merges chunks < 300 words with neighbors; force-splits chunks > 1000 words at midpoint sentence boundaries | Ensures consistent chunk sizes for optimal retrieval |

**Genre-aware behavior:**
- **Gitanjali poems**: Each numbered poem (e.g., "42.") is preserved as a complete, atomic unit.
- **Nationalism/Sadhana essays**: Paragraph groups maintain argumentative coherence.
- **The Home and the World**: Chapter boundaries are detected and respected.
- **Philosophical prose**: Semantic valleys catch subtle topic shifts that lack structural markers.

### 2. Retriever with Deduplication

The retriever (`rag/retriever.py`, 422 lines) goes beyond simple vector similarity search by implementing **greedy maximal-marginal-coverage deduplication**:

1. **Oversampling**: Fetches `3× k` candidate documents from ChromaDB.
2. **Pairwise similarity matrix**: Computes cosine similarity between all candidate embeddings.
3. **Greedy selection**: Iterates candidates in relevance order, accepting each only if its similarity to all previously accepted documents is below a `0.97` threshold.

This prevents near-verbatim duplicate passages — a common problem when paragraph-merging creates overlapping text across chunk boundaries.

### 3. Generator with Strict Grounding

The generator (`rag/generator.py`, 671 lines) enforces factual grounding through prompt engineering and structured output parsing:

- **Context budget**: 12,000 characters (~3,000 tokens). Lower-ranked passages are truncated first; the top-ranked passage is always included in full.
- **System prompt**: Instructs the model to act as "ThakuRAG, a retrieval-grounded expert on Rabindranath Tagore" with strict rules:
  - Use ONLY the supplied context passages
  - Never fabricate quotes or facts
  - Cite passages using `[N]` numbered markers
  - Maintain a literary, scholarly tone
- **Retry logic**: Exponential backoff (1s → 2s → 4s), retries on 429 rate limits, 5xx server errors, and network timeouts. Does not retry on 4xx client errors.
- **Response parsing**: Regex-based extraction of "Answer:" and "Sources:" sections, with fallback to raw text if the model doesn't follow the expected format.

### 4. API Design

The FastAPI backend follows production best practices:

- **Versioned routing**: All endpoints under `/api/v1/`
- **Pydantic validation**: Strict request/response schemas with `extra = "forbid"` to reject unexpected fields
- **Async wrapping**: Sync RAG calls wrapped in `asyncio.to_thread()` to avoid blocking the event loop
- **Singleton pattern**: Retriever and generator initialized once at startup via lifespan context manager
- **Global exception handler**: Catches unhandled exceptions and returns generic 500 responses (no stack trace leakage)
- **Health/Version endpoints**: `GET /health` and `GET /version` for monitoring and deployment verification

### 5. Frontend Design Philosophy

The React frontend balances literary aesthetics with modern AI interface patterns:

- **Typography**: Cormorant Garamond (serif headings), Inter (body), Noto Serif Bengali (decorative elements)
- **Color palette**: Warm parchment (#F8F4EC) background, dark brown (#3D2F1C) accents — evoking aged manuscripts
- **Bengali decorative layer**: 25 Bengali glyphs (অ, আ, ই, ক, etc.) rendered at near-invisible opacity as a cultural watermark
- **Chat UX**: Claude/Perplexity-inspired interface with markdown rendering, source attribution pills, and animated loading states via Framer Motion

---

## Corpus

ThakuRAG indexes 10 works by Rabindranath Tagore (~1.8 MB of raw text), sourced from Project Gutenberg:

| Work | Genre | Description |
|------|-------|-------------|
| **Gitanjali** | Poetry | Nobel Prize-winning collection of 103 prose poems |
| **Sadhana: The Realisation of Life** | Philosophy | Essays on the relationship between the individual soul and the universe |
| **Nationalism** | Political essays | Critique of Western nationalism and its impact on Eastern civilizations |
| **The Home and the World** | Novel | Story of political awakening set during the Swadeshi movement |
| **My Reminiscences** | Autobiography | Tagore's reflections on his early life and artistic development |
| **Stories from Tagore** | Short stories | Collection of Bengali short fiction in English translation |
| **Glimpses of Bengal** | Letters | Personal letters offering intimate views of Bengali life |
| **The Gardener** | Poetry | Love poems exploring desire, longing, and union |
| **The Crescent Moon** | Poetry | Poems celebrating childhood and the parent-child bond |
| **Rabindranath Tagore** | Biography | Biographical overview of Tagore's life and legacy |

---

## Project Structure

```
ThakuRAG/
├── api/                          # FastAPI backend
│   ├── main.py                   # App entrypoint, CORS, lifespan
│   ├── dependencies.py           # Singleton RAG component management
│   ├── routes/
│   │   ├── chat.py               # POST /api/v1/chat
│   │   └── ops.py                # GET /api/v1/health, /api/v1/version
│   └── schemas/
│       ├── request.py            # ChatRequest (query, top_k, temperature)
│       └── response.py           # ChatResponse, SourceReference, Usage, etc.
├── rag/                          # RAG pipeline core
│   ├── retriever.py              # Semantic search + deduplication over ChromaDB
│   └── generator.py              # DeepSeek LLM prompt engineering + generation
├── indexer/                      # Corpus processing pipeline
│   ├── semantic_chunker.py       # 4-layer hierarchical semantic chunking
│   └── ingest_to_chromadb.py     # End-to-end: chunk → embed → store
├── assets/                       # 10 Tagore texts from Project Gutenberg (~1.8 MB)
├── client/                       # React frontend
│   ├── src/
│   │   ├── App.tsx               # Root component with conditional hero/chat views
│   │   ├── components/           # Navbar, HeroSection, SourceCard, BengaliBackground
│   │   ├── features/chat/        # ChatInterface, ChatInputForm, MessageItem
│   │   ├── hooks/useChat.ts      # Chat state management hook
│   │   ├── services/api.ts       # Fetch-based API client
│   │   ├── types/                # TypeScript interfaces mirroring Pydantic schemas
│   │   └── layouts/              # BackgroundSystem with Bengali decorative layer
│   ├── package.json
│   └── vite.config.ts
├── Dockerfile                    # Python 3.13-slim, CPU-only PyTorch, pre-cached model
├── docker-compose.yml            # Single service + persistent ChromaDB volume
├── requirements.txt              # Python dependencies
├── pyproject.toml                # Project metadata (uv package manager)
├── .env.example                  # Environment variable template
├── .dockerignore
└── .gitignore
```

---

## Getting Started

### Prerequisites

- Python 3.13+
- Node.js 18+
- Docker & Docker Compose
- A [DeepSeek API key](https://platform.deepseek.com)

### Local Development

**1. Clone and configure:**
```bash
git clone https://github.com/your-username/ThakuRAG.git
cd ThakuRAG
cp .env.example .env
# Edit .env and add your DEEPSEEK_API_KEY
```

**2. Backend setup:**
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Index the corpus (one-time)
python -m indexer.ingest_to_chromadb

# Start the API server
python -m api.main
```

**3. Frontend setup:**
```bash
cd client
npm install
npm run dev
```

The frontend will be available at `http://localhost:5173` and the API at `http://localhost:8000/docs`.

### Docker Deployment

```bash
cp .env.example .env
# Edit .env with your DEEPSEEK_API_KEY

docker compose up -d --build

# Index the corpus inside the container (one-time)
docker compose exec backend python -m indexer.ingest_to_chromadb
```

---

## Environment Variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `DEEPSEEK_API_KEY` | **Yes** | — | API key for the DeepSeek LLM |
| `DEEPSEEK_MODEL` | No | `deepseek-chat` | DeepSeek model identifier |
| `EMBEDDING_MODEL` | No | `all-MiniLM-L6-v2` | HuggingFace sentence-transformer model |
| `CHROMA_DIR` | No | `./chroma_db` | Path to ChromaDB persistence directory |
| `CORS_ORIGINS` | No | `*` | Comma-separated allowed origins |
| `API_HOST` | No | `0.0.0.0` | FastAPI bind address |
| `API_PORT` | No | `8000` | FastAPI bind port |
| `VITE_API_BASE_URL` | No | `http://localhost:8000/api/v1` | Backend URL for the frontend |

---

## API Reference

### `POST /api/v1/chat`

Send a natural-language question about Tagore's works.

**Request:**
```json
{
  "query": "What is the main theme of Gitanjali?",
  "top_k": 5,
  "temperature": 0.7
}
```

**Response:**
```json
{
  "answer": "Gitanjali explores the soul's yearning for union with the divine...",
  "sources": [
    { "book_title": "Gitanjali", "section_title": "42." },
    { "book_title": "Gitanjali", "section_title": "96." }
  ],
  "model": "deepseek-chat",
  "usage": {
    "total_tokens": 1250,
    "prompt_tokens": 980,
    "completion_tokens": 270
  }
}
```

### `GET /api/v1/health`

```json
{ "status": "healthy" }
```

### `GET /api/v1/version`

```json
{ "version": "1.0.0" }
```

---

## Key Engineering Decisions

| Decision | Rationale |
|----------|-----------|
| **all-MiniLM-L6-v2 for embeddings** | Lightweight (80MB), CPU-friendly, 384-dim vectors. Same model used consistently across chunking, indexing, and retrieval to avoid embedding space mismatches. |
| **ChromaDB over Pinecone/Weaviate** | Zero-infrastructure vector store with native persistence. Ideal for a single-server deployment; no external service dependency. |
| **DeepSeek over GPT-4/Claude** | Cost-effective OpenAI-compatible API with strong instruction-following. Easy to swap models by changing one env var. |
| **CPU-only PyTorch in Docker** | Saves ~4 GB of CUDA libraries. Embedding inference on CPU is fast enough for the corpus size; GPU would be wasted cost on a t3.small EC2. |
| **4-layer chunking over RecursiveCharacterTextSplitter** | Tagore's corpus spans poetry, novels, and essays — each needs different segmentation. A fixed character splitter would break poems mid-stanza and split arguments mid-sentence. |
| **Deduplication in retriever** | The paragraph-merging step in chunking can create overlapping text across boundaries. Without dedup, top-5 results might contain 3 near-identical passages. |
| **Context in user turn (not system)** | DeepSeek's RLHF training optimizes for instruction-following when context and question appear together in the user turn, producing better grounding than system-prompt injection. |
| **Pre-downloading model in Dockerfile** | Prevents a 200MB download on first container startup, which would cause health check timeouts and slow cold starts on EC2. |

---

## Technology Stack

| Category | Technologies |
|----------|-------------|
| **Backend** | Python 3.13, FastAPI, Uvicorn, Pydantic v2 |
| **Frontend** | React 19, TypeScript 6, Vite 8, Tailwind CSS 4, Framer Motion |
| **RAG Pipeline** | LangChain, Sentence-Transformers, ChromaDB, NumPy, scikit-learn |
| **LLM** | DeepSeek (via OpenAI-compatible API) |
| **Infrastructure** | Docker, Docker Compose, Nginx, Certbot, AWS EC2, Route 53 |

---

## License

This project is licensed under the MIT License. The Tagore texts in the `assets/` directory are sourced from [Project Gutenberg](https://www.gutenberg.org/) and are in the public domain.

---

<div align="center">

*"Where the mind is without fear and the head is held high"*
— Rabindranath Tagore, Gitanjali

</div>
