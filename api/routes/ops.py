"""
api/routes/ops.py
=================
Operational endpoints for monitoring and versioning.
"""

import logging

from fastapi import APIRouter

from api.schemas.response import HealthResponse, VersionResponse

logger = logging.getLogger(__name__)

router = APIRouter(tags=["ops"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    description="Returns the health status of the API.",
)
async def health_check() -> HealthResponse:
    """
    Verify the service is running and responsive.
    """
    logger.debug("Health check requested.")
    return HealthResponse(status="healthy")


@router.get(
    "/version",
    response_model=VersionResponse,
    summary="API version",
    description="Returns the current version of the API.",
)
async def version_check() -> VersionResponse:
    """
    Return the deployed API version.
    """
    logger.debug("Version check requested.")
    # You could dynamically read this from pyproject.toml or env
    return VersionResponse(version="1.0.0")
