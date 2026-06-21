"""
api/routes/chat.py
==================
Chat endpoint: retrieves documents and generates an answer.
"""

import asyncio
import logging
from typing import List

from fastapi import APIRouter, Depends, HTTPException, status

from api.dependencies import get_generator, get_retriever
from api.schemas.request import ChatRequest
from api.schemas.response import ChatResponse, SourceReference, Usage

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/chat", response_model=ChatResponse)
async def chat_endpoint(
    request: ChatRequest,
    retriever = Depends(get_retriever),
    generator = Depends(get_generator),
) -> ChatResponse:
    """
    Process a user query:

        1. Retrieve relevant passages using the retriever.
        2. Generate an answer with DeepSeek using the retrieved context.
        3. Return the formatted answer, sources, and token usage.

    The logic mirrors the CLI but runs asynchronously.
    """
    logger.info("Chat request: query=%r", request.query[:100])

    try:
        # 1. Retrieve documents (sync method → run in thread pool)
        documents = await asyncio.to_thread(
            retriever.search,
            request.query,
            k=request.top_k,
        )

        if not documents:
            logger.warning("No documents retrieved for query: %s", request.query)

        # 2. Generate answer (sync generator.generate)
        response = await asyncio.to_thread(
            generator.generate,
            request.query,
            documents,
            # if your generator supports temperature, pass it here:
            # temperature=request.temperature,
        )

        # 3. Build sources from document metadata
        sources: List[SourceReference] = []
        for doc in documents:
            meta = getattr(doc, "metadata", {}) or {}
            book = meta.get("book_title", "Unknown")
            section = meta.get("section_title", "Unknown")
            sources.append(SourceReference(book=book, section=section))

        # 4. Build usage info if available
        usage = None
        if response.usage:
            usage = Usage(
                total_tokens=response.usage.get("total_tokens"),
                prompt_tokens=response.usage.get("prompt_tokens"),
                completion_tokens=response.usage.get("completion_tokens"),
            )

        logger.info(
            "Chat completed: answer_len=%d, sources=%d, tokens=%s",
            len(response.formatted),
            len(sources),
            response.usage.get("total_tokens") if response.usage else None,
        )

        return ChatResponse(
            answer=response.formatted,
            sources=sources,
            model=response.model,
            usage=usage,
        )

    except Exception as exc:
        logger.error("Error in chat endpoint: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An internal error occurred while processing your request.",
        ) from exc