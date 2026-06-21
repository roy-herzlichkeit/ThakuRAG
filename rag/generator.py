"""
generator.py
============
Production-quality answer generator for the ThakuRAG system.

Architecture
------------
The Generator class sits at the final stage of the RAG pipeline:

    query
      │
      ▼
  Retriever.search()          ← retriever.py
      │  list[Document]
      ▼
  Generator.generate()        ← this file
      ├── build_context()     assemble numbered context blocks from Documents
      ├── build_prompt()      inject context + question into system/user messages
      └── _call_api()         POST to DeepSeek chat completions endpoint
      │
      ▼
  GeneratorResponse           structured result: answer + sources + token usage

Design decisions
----------------
1. CONTEXT ASSEMBLY (build_context)
   Each retrieved Document becomes a numbered, labelled block so the model
   can ground its citations precisely:

       [1] Gitanjali (poem 42.)
       ─────────────────────────
       <chunk text>

   Numbering lets the system prompt instruct the model to cite [1], [2] …
   rather than free-form titles, which are easier to parse from the response.

2. PROMPT DESIGN (build_prompt)
   Two messages — system + user — following the OpenAI/DeepSeek convention:
   - System: establishes persona, grounding rules, output format contract.
   - User: supplies the numbered context blocks and the question.
   Keeping context in the user turn (not the system turn) matches how
   DeepSeek's RLHF training distributes attention.

3. API CALL (_call_api)
   Uses the `openai` SDK pointed at DeepSeek's base URL — DeepSeek's
   API is OpenAI-compatible, so this avoids a bespoke HTTP client while
   keeping the dependency minimal. Retries on transient 5xx/429 errors
   with exponential backoff (max 3 attempts).

4. RESPONSE PARSING (_parse_response)
   Extracts the structured "Answer: … Sources: …" sections from the raw
   text. Falls back to returning the full text as the answer if the model
   deviates from the format contract, rather than raising an exception.

5. SOURCE ATTRIBUTION
   Sources are built from Document metadata (book_title, section_title,
   chunk_id) and attached both as structured objects and as inline
   citations in the formatted answer — so the caller can render them
   however they like.

Author  : SW Engineer, Visa (RAG Learning Track)
Python  : 3.10+
"""

from __future__ import annotations

import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import Optional
from dotenv import load_dotenv

from langchain_core.documents import Document
from openai import OpenAI, APIStatusError, APITimeoutError, APIConnectionError

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("ThakuRAG.Generator")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

load_dotenv()

DEEPSEEK_BASE_URL: str = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL: str = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
DEEPSEEK_API_KEY=os.environ.get("DEEPSEEK_API_KEY")

# Generation parameters
DEFAULT_MAX_TOKENS: int = 1024
DEFAULT_TEMPERATURE: float = 0.2      # low: factual grounding over creativity
DEFAULT_TOP_P: float = 0.95

# Retry configuration for transient API errors
MAX_RETRIES: int = 3
RETRY_BASE_DELAY: float = 1.0         # seconds; doubles on each retry

# Hard cap on context characters sent to the model.
# ~12 000 chars ≈ 3 000 tokens; well within deepseek-chat's 32k context.
MAX_CONTEXT_CHARS: int = 12_000

# System persona and grounding rules — the core of ThakuRAG's behaviour contract.
SYSTEM_PROMPT: str = """You are ThakuRAG, a retrieval-grounded expert on Rabindranath Tagore.

RULES (follow strictly):
1. Use ONLY the supplied context passages to answer the question.
2. If the answer is not supported by the retrieved context, respond exactly:
   "I could not find sufficient information in the indexed Tagore corpus."
3. Never fabricate facts, dates, quotes, or titles not present in the context.
4. Always attribute your answer to specific source passages using [N] citation markers.
5. Be precise and literary in tone — you are speaking about a Nobel laureate.

OUTPUT FORMAT (always use this exact structure):
Answer: <your grounded answer, citing sources inline as [1], [2], …>

Sources:
* [1] <book_title> — <section_title>  (<chunk_id>)
* [2] <book_title> — <section_title>  (<chunk_id>)
…"""

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class SourceAttribution:
    """Structured source reference extracted from a retrieved Document."""
    index: int                    # 1-based citation number used in the answer
    chunk_id: str
    book_title: str
    section_title: str
    source_file: str

    def as_citation(self) -> str:
        """Return the formatted citation line shown under 'Sources:'."""
        section = self.section_title or "—"
        return f"[{self.index}] {self.book_title} — {section}  ({self.chunk_id})"


@dataclass
class GeneratorResponse:
    """
    Structured result returned by Generator.generate().

    Attributes
    ----------
    question : str
        The original question posed by the user.
    answer : str
        The grounded answer text, with inline [N] citation markers.
    sources : list[SourceAttribution]
        Ordered list of sources cited in the answer.
    formatted : str
        Full formatted response (answer + sources block) ready for display.
    model : str
        DeepSeek model identifier used.
    usage : dict
        Token usage reported by the API (prompt_tokens, completion_tokens, total_tokens).
    raw_response : str
        The unmodified text returned by the model, preserved for debugging.
    """
    question: str
    answer: str
    sources: list[SourceAttribution]
    formatted: str
    model: str
    usage: dict = field(default_factory=dict)
    raw_response: str = ""

    def __str__(self) -> str:
        return self.formatted


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------

class Generator:
    """
    RAG answer generator powered by the DeepSeek chat completions API.

    Parameters
    ----------
    api_key : str | None
        DeepSeek API key. If None, reads from the ``DEEPSEEK_API_KEY``
        environment variable. Raises ``ValueError`` if neither is set.
    model : str
        DeepSeek model identifier (default: ``deepseek-chat``).
    max_tokens : int
        Maximum tokens in the generated answer.
    temperature : float
        Sampling temperature. Lower = more deterministic / factual.
    max_context_chars : int
        Hard character limit on the assembled context string. Chunks are
        truncated in order of decreasing relevance if the limit is hit.

    Example
    -------
    >>> from rag.retriever import build_retriever
    >>> from rag.generator import Generator
    >>>
    >>> retriever = build_retriever()
    >>> generator = Generator()
    >>>
    >>> docs = retriever.search("What does Tagore say about the soul?")
    >>> response = generator.generate("What does Tagore say about the soul?", docs)
    >>> print(response)
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = DEEPSEEK_MODEL,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
        top_p: float = DEFAULT_TOP_P,
        max_context_chars: int = MAX_CONTEXT_CHARS,
    ) -> None:
        resolved_key = api_key or os.getenv("DEEPSEEK_API_KEY")
        if not resolved_key:
            raise ValueError(
                "DeepSeek API key is required. Set the DEEPSEEK_API_KEY "
                "environment variable or pass api_key= to Generator()."
            )

        self._model = model
        self._max_tokens = max_tokens
        self._temperature = temperature
        self._top_p = top_p
        self._max_context_chars = max_context_chars

        # DeepSeek's API is OpenAI-compatible; point the SDK at their base URL.
        self._client = OpenAI(
            api_key=resolved_key,
            base_url=DEEPSEEK_BASE_URL,
        )

        logger.info(
            "Generator initialised — model=%s  max_tokens=%d  temperature=%.2f",
            self._model, self._max_tokens, self._temperature,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build_context(self, documents: list[Document]) -> tuple[str, list[SourceAttribution]]:
        """
        Assemble a numbered context string and source list from retrieved Documents.

        Each document becomes a labelled block::

            [1] Gitanjali — 42.
            ──────────────────────────────────────
            <chunk text>

        The blocks are concatenated in retrieval-rank order (highest relevance
        first). If the total length exceeds ``max_context_chars``, later blocks
        are truncated to fit — we always preserve at least one full block so
        the model has something to work with.

        Parameters
        ----------
        documents : list[Document]
            Retrieved LangChain Documents from Retriever.search().

        Returns
        -------
        context_str : str
            Formatted context ready for injection into the prompt.
        sources : list[SourceAttribution]
            Parallel list of structured source metadata (1-based index).
        """
        if not documents:
            return "", []

        blocks: list[str] = []
        sources: list[SourceAttribution] = []
        total_chars = 0

        for idx, doc in enumerate(documents, start=1):
            meta = doc.metadata
            book = meta.get("book_title", "Unknown")
            section = meta.get("section_title") or "—"
            chunk_id = meta.get("chunk_id", f"chunk_{idx}")
            source_file = meta.get("source_file", "")

            source = SourceAttribution(
                index=idx,
                chunk_id=chunk_id,
                book_title=book,
                section_title=section,
                source_file=source_file,
            )
            sources.append(source)

            header = f"[{idx}] {book} — {section}"
            divider = "─" * min(len(header), 60)
            block = f"{header}\n{divider}\n{doc.page_content.strip()}"

            # Enforce the character budget; always include block 1 in full.
            remaining = self._max_context_chars - total_chars
            if idx > 1 and len(block) > remaining:
                if remaining < 200:
                    logger.debug(
                        "Context budget exhausted at block %d; omitting remainder.", idx
                    )
                    break
                block = block[:remaining] + "\n… [truncated]"
                blocks.append(block)
                total_chars += len(block)
                break

            blocks.append(block)
            total_chars += len(block)

        context_str = "\n\n".join(blocks)
        logger.debug(
            "Context assembled: %d blocks, %d chars.", len(blocks), len(context_str)
        )
        return context_str, sources

    def build_prompt(
        self,
        question: str,
        context: str,
    ) -> list[dict]:
        """
        Construct the DeepSeek messages payload.

        Returns a two-message list:
        - ``system``: ThakuRAG persona + grounding rules + format contract.
        - ``user``: numbered context blocks followed by the question.

        The context lives in the user turn (not the system turn) because
        DeepSeek's training distributes retrieval-grounding attention more
        effectively when context and question arrive together.

        Parameters
        ----------
        question : str
            The user's natural-language question.
        context : str
            Assembled context string from build_context().

        Returns
        -------
        list[dict]
            Messages list suitable for the OpenAI chat completions API.
        """
        user_content = (
            "CONTEXT PASSAGES\n"
            "════════════════\n"
            f"{context}\n\n"
            "════════════════\n"
            f"QUESTION: {question}"
        )

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_content},
        ]

        logger.debug(
            "Prompt built — system: %d chars | user: %d chars",
            len(SYSTEM_PROMPT),
            len(user_content),
        )
        return messages

    def generate(
        self,
        question: str,
        documents: list[Document],
    ) -> GeneratorResponse:
        """
        Full RAG generation pipeline: context → prompt → API call → response.

        Parameters
        ----------
        question : str
            The user's natural-language question.
        documents : list[Document]
            Retrieved Documents from Retriever.search().

        Returns
        -------
        GeneratorResponse
            Structured result containing the grounded answer, source list,
            token usage, and the raw model output.

        Raises
        ------
        RuntimeError
            If all retry attempts fail due to API errors.
        """
        if not question.strip():
            raise ValueError("question must be a non-empty string.")

        if not documents:
            logger.warning("generate() called with no documents — model has no context.")

        logger.info("Generating answer for: %r", question[:120])

        context, sources = self.build_context(documents)
        messages = self.build_prompt(question, context)

        raw_text, usage, model_used = self._call_api(messages)

        answer, parsed_sources = self._parse_response(raw_text, sources)

        formatted = self._format_output(answer, parsed_sources)

        response = GeneratorResponse(
            question=question,
            answer=answer,
            sources=parsed_sources,
            formatted=formatted,
            model=model_used,
            usage=usage,
            raw_response=raw_text,
        )

        logger.info(
            "Generation complete — %d tokens used (%d prompt + %d completion).",
            usage.get("total_tokens", 0),
            usage.get("prompt_tokens", 0),
            usage.get("completion_tokens", 0),
        )
        return response

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _call_api(
        self,
        messages: list[dict],
    ) -> tuple[str, dict, str]:
        """
        POST to DeepSeek chat completions with retry logic.

        Retries on:
        - 429 Too Many Requests  (rate limit)
        - 5xx Server Error       (transient)
        - Timeout / connection errors

        Does NOT retry on 4xx client errors (bad key, invalid request).

        Returns
        -------
        (response_text, usage_dict, model_name)
        """
        last_exc: Optional[Exception] = None

        for attempt in range(1, MAX_RETRIES + 1):
            try:
                logger.debug("API call attempt %d/%d", attempt, MAX_RETRIES)

                completion = self._client.chat.completions.create(
                    model=self._model,
                    messages=messages,
                    max_tokens=self._max_tokens,
                    temperature=self._temperature,
                    top_p=self._top_p,
                    stream=False,
                )

                text = completion.choices[0].message.content or ""
                usage = {
                    "prompt_tokens":     completion.usage.prompt_tokens,
                    "completion_tokens": completion.usage.completion_tokens,
                    "total_tokens":      completion.usage.total_tokens,
                }
                model_used = completion.model or self._model
                return text, usage, model_used

            except APIStatusError as exc:
                # 4xx errors (except 429) are not retriable — fail immediately.
                if exc.status_code not in (429, 500, 502, 503, 504):
                    logger.error(
                        "Non-retriable API error %d: %s", exc.status_code, exc.message
                    )
                    raise
                last_exc = exc
                logger.warning(
                    "API error %d on attempt %d/%d: %s",
                    exc.status_code, attempt, MAX_RETRIES, exc.message,
                )

            except (APITimeoutError, APIConnectionError) as exc:
                last_exc = exc
                logger.warning(
                    "Network error on attempt %d/%d: %s", attempt, MAX_RETRIES, exc
                )

            if attempt < MAX_RETRIES:
                delay = RETRY_BASE_DELAY * (2 ** (attempt - 1))   # 1s, 2s, 4s
                logger.info("Retrying in %.1fs…", delay)
                time.sleep(delay)

        raise RuntimeError(
            f"DeepSeek API call failed after {MAX_RETRIES} attempts."
        ) from last_exc

    def _parse_response(
        self,
        raw_text: str,
        sources: list[SourceAttribution],
    ) -> tuple[str, list[SourceAttribution]]:
        """
        Extract the answer section and resolve which sources were actually cited.

        Parsing strategy
        ----------------
        1. Split on ``Sources:`` (case-insensitive) to isolate the answer block.
        2. Strip the ``Answer:`` prefix if present.
        3. Scan the answer for ``[N]`` citation markers and keep only the
           corresponding SourceAttribution objects — this avoids surfacing
           sources the model chose not to reference.
        4. If the model didn't follow the format, return the full text as the
           answer with all sources attached (graceful degradation).

        Parameters
        ----------
        raw_text : str
            Unmodified model output.
        sources : list[SourceAttribution]
            All sources passed into context (may be a superset of cited ones).

        Returns
        -------
        (answer_text, cited_sources)
        """
        if not raw_text.strip():
            return "No response generated.", []

        # Split on "Sources:" delimiter
        parts = re.split(r"\n\s*Sources\s*:", raw_text, maxsplit=1, flags=re.IGNORECASE)
        answer_block = parts[0].strip()

        # Strip leading "Answer:" label if model included it
        answer_text = re.sub(r"^Answer\s*:\s*", "", answer_block, flags=re.IGNORECASE).strip()

        # Find all [N] citation indices referenced in the answer
        cited_indices: set[int] = {
            int(m) for m in re.findall(r"\[(\d+)\]", raw_text)
        }

        # Filter sources to only those actually cited; preserve order
        cited_sources = [s for s in sources if s.index in cited_indices]

        # If no citations were found but sources exist, include them all
        # (model may have answered without inline markers)
        if not cited_sources and sources:
            logger.debug("No inline citations detected; attaching all context sources.")
            cited_sources = sources

        logger.debug(
            "Parsed response — answer: %d chars | cited sources: %d",
            len(answer_text),
            len(cited_sources),
        )
        return answer_text, cited_sources

    @staticmethod
    def _format_output(
        answer: str,
        sources: list[SourceAttribution],
    ) -> str:
        """
        Render the final human-readable response string.

        Format::

            Answer:
            <answer text>

            Sources:
            * [1] Gitanjali — 42.  (gitanjali_0041)
            * [2] Sadhana — CHAPTER III  (sadhana_0012)
        """
        lines = ["Answer:", answer, "", "Sources:"]
        if sources:
            for src in sources:
                lines.append(f"* {src.as_citation()}")
        else:
            lines.append("* (no sources attributed)")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Module-level factory
# ---------------------------------------------------------------------------

def build_generator(
    api_key: str = DEEPSEEK_API_KEY,
    model: str = DEEPSEEK_MODEL,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
) -> Generator:
    """
    Factory function — preferred entry point for application code.

    Reads ``DEEPSEEK_API_KEY`` from the environment if ``api_key`` is not
    supplied. Raises ``ValueError`` if the key cannot be found.

    Example
    -------
    >>> from rag.generator import build_generator
    >>> gen = build_generator()
    >>> response = gen.generate("What is Tagore's view of nature?", docs)
    >>> print(response)
    """
    return Generator(
        api_key=api_key,
        model=model,
        max_tokens=max_tokens,
        temperature=temperature,
    )


# ---------------------------------------------------------------------------
# CLI smoke test  (python -m rag.generator)
# ---------------------------------------------------------------------------

def _smoke_test() -> None:
    """
    End-to-end smoke test: retriever → generator.
    Requires DEEPSEEK_API_KEY in the environment.
    """
    from rag.retriever import build_retriever   # local import to avoid circular dep

    print("=" * 70)
    print("THAKURAG — GENERATOR SMOKE TEST")
    print("=" * 70)

    retriever = build_retriever()
    generator = build_generator()

    questions = [
        "What does Tagore say about the soul's union with the infinite?",
        "How does Tagore critique nationalism in his essays?",
        "Describe the imagery of light and darkness in Gitanjali.",
    ]

    for question in questions:
        print(f"\nQ: {question}")
        print("-" * 70)
        docs = retriever.search(question, k=5)
        response = generator.generate(question, docs)
        print(response.formatted)
        print(f"\n[Tokens used: {response.usage.get('total_tokens', 'n/a')}]")

    print("\n" + "=" * 70)
    print("Smoke test complete.")


if __name__ == "__main__":
    _smoke_test()
