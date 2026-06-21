"""
api/schemas/response.py
=======================
Pydantic models for outgoing API responses.
"""

from typing import List, Optional

from pydantic import BaseModel, Field


class SourceReference(BaseModel):
    """
    A single source reference extracted from a retrieved document's metadata.
    """

    book: str = Field(
        ...,
        description="Title of the book or corpus source.",
        examples=["Gitanjali", "Sadhana"],
    )
    section: str = Field(
        ...,
        description="Section, chapter, or page identifier within the source.",
        examples=["INTRODUCTION", "Poem 1"],
    )

    model_config = {"extra": "forbid"}


class Usage(BaseModel):
    """
    Token usage statistics returned by the generation model.
    """

    total_tokens: Optional[int] = Field(
        None,
        description="Total number of tokens consumed (prompt + completion).",
        examples=[342],
    )
    prompt_tokens: Optional[int] = Field(
        None,
        description="Number of tokens in the prompt (context + instruction).",
        examples=[200],
    )
    completion_tokens: Optional[int] = Field(
        None,
        description="Number of tokens generated in the completion.",
        examples=[142],
    )

    model_config = {"extra": "forbid"}


class ChatResponse(BaseModel):
    """
    Response model for the chat endpoint.
    """

    answer: str = Field(
        ...,
        description="Formatted answer with inline citations, e.g., [1], [2].",
        examples=[
            "*Gitanjali* (Song Offerings) is a collection of prose translations "
            "made by Rabindranath Tagore himself from his original Bengali poems [2]."
        ],
    )
    sources: List[SourceReference] = Field(
        default_factory=list,
        description="List of source references used in the answer.",
    )
    model: Optional[str] = Field(
        None,
        description="Identifier of the generative model used.",
        examples=["deepseek-v4-flash"],
    )
    usage: Optional[Usage] = Field(
        None,
        description="Token usage statistics for the generation step.",
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "answer": "Gitanjali (Song Offerings) is a collection...",
                    "sources": [
                        {"book": "Gitanjali", "section": "INTRODUCTION"},
                        {"book": "Nationalism", "section": "NATIONALISM IN THE WEST"},
                    ],
                    "model": "deepseek-v4-flash",
                    "usage": {"total_tokens": 3540, "prompt_tokens": 3336, "completion_tokens": 204},
                }
            ]
        },
        "extra": "forbid",
    }


class HealthResponse(BaseModel):
    """
    Response model for the health check endpoint.
    """

    status: str = Field(
        ...,
        description="Health status of the API.",
        examples=["healthy", "degraded"],
    )

    model_config = {"json_schema_extra": {"examples": [{"status": "healthy"}]}}


class VersionResponse(BaseModel):
    """
    Response model for the version endpoint.
    """

    version: str = Field(
        ...,
        description="Current version of the API.",
        examples=["1.0.0"],
    )

    model_config = {"json_schema_extra": {"examples": [{"version": "1.0.0"}]}}