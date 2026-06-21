"""
api/schemas/request.py
======================
Pydantic models for incoming API requests.
"""

from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    """
    Request model for the chat endpoint.

    Attributes:
        query: User's question (min 1, max 2000 characters).
        top_k: Number of documents to retrieve (1–20, default 5).
        temperature: Sampling temperature for generation (0.0–1.0, default 0.7).
    """

    query: str = Field(
        ...,
        description="The user's question to be answered using RAG.",
        min_length=1,
        max_length=2000,
        examples=["What is the message of Gitanjali?"],
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of relevant documents to retrieve from the corpus.",
        examples=[5, 10],
    )

    temperature: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="Controls randomness of generation. Lower = more deterministic.",
        examples=[0.3, 0.7, 0.9],
    )

    @field_validator("query")
    @classmethod
    def validate_query(cls, v: str) -> str:
        """Strip extra whitespace and ensure the query is not empty after stripping."""
        stripped = v.strip()
        if not stripped:
            raise ValueError("Query cannot be empty or only whitespace.")
        return stripped

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "query": "Tell me about Gitanjali.",
                    "top_k": 5,
                    "temperature": 0.7,
                }
            ]
        },
        "extra": "forbid",  # Reject unexpected fields
    }