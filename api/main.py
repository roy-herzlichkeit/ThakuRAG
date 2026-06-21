"""
api/main.py
===========
FastAPI entrypoint for ThakuRAG.

Responsibilities:
  - Configure the FastAPI application with metadata, CORS, and logging.
  - Register routers (chat endpoints).
  - Manage startup and shutdown events (initialize/cleanup RAG components).
  - Expose a health check endpoint.
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from api.dependencies import initialize_rag, shutdown_rag
from api.routes import chat

# ---------------------------------------------------------------------------
# Logging configuration
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("ThakuRAG.api")


# ---------------------------------------------------------------------------
# Health response model
# ---------------------------------------------------------------------------

class HealthResponse(BaseModel):
    """Response model for the health check endpoint."""

    status: str = Field(..., description="Health status of the API", example="healthy")


# ---------------------------------------------------------------------------
# Lifespan context manager
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Handle startup and shutdown events.

    Startup:
        - Initialize retriever and generator (singletons) once.
    Shutdown:
        - Perform any necessary cleanup (e.g., close connections).
    """
    logger.info("Starting ThakuRAG API...")
    try:
        initialize_rag()  # builds retriever and generator
    except Exception as exc:
        logger.critical("Failed to initialise RAG components: %s", exc, exc_info=True)
        raise  # prevent the app from starting if RAG fails

    yield  # application runs here

    logger.info("Shutting down ThakuRAG API...")
    shutdown_rag()  # optional cleanup


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="ThakuRAG API",
    description="RAG API for Rabindranath Tagore corpus",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)


# ---------------------------------------------------------------------------
# CORS configuration
# ---------------------------------------------------------------------------

# Allow all origins in development; restrict to specific domains in production
# You can override via environment variable: CORS_ORIGINS="https://example.com,https://app.example.com"
import os

cors_origins = os.getenv("CORS_ORIGINS", "*")
if cors_origins == "*":
    origins = ["*"]
else:
    origins = [origin.strip() for origin in cors_origins.split(",")]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Include routers
# ---------------------------------------------------------------------------

app.include_router(chat.router, prefix="/api/v1", tags=["chat"])


# ---------------------------------------------------------------------------
# Health check endpoint
# ---------------------------------------------------------------------------

@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["health"],
    summary="Health check",
    description="Returns the health status of the API.",
)
async def health_check() -> HealthResponse:
    """
    Health endpoint to verify the service is running.

    Returns:
        HealthResponse: JSON with status "healthy".
    """
    # Optionally, you can add checks for DB connectivity, etc.
    # For now, we assume if we're responding, the API is healthy.
    return HealthResponse(status="healthy")


# ---------------------------------------------------------------------------
# Optional global exception handler
# ---------------------------------------------------------------------------

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Catch any unhandled exception and return a generic 500 error."""
    logger.error("Unhandled exception: %s", exc, exc_info=True)
    from fastapi.responses import JSONResponse
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error. Please try again later."},
    )


# ---------------------------------------------------------------------------
# Direct execution (for debugging)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)