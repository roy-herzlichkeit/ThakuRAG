"""
api/dependencies.py
===================
Provide singleton instances of Retriever and Generator.
Uses the same build_* functions as the CLI main.
"""

import logging
from typing import Optional

from rag.retriever import build_retriever
from rag.generator import build_generator

logger = logging.getLogger(__name__)

_retriever = None
_generator = None


def initialize_rag() -> None:
    """Initialise retriever and generator exactly once."""
    global _retriever, _generator
    if _retriever is None:
        logger.info("Building retriever...")
        _retriever = build_retriever()
    if _generator is None:
        logger.info("Building generator...")
        _generator = build_generator()


def shutdown_rag() -> None:
    """Cleanup if needed (e.g., close connections)."""
    # If your components have close() methods, call them here.
    # For now, just clear the globals.
    global _retriever, _generator
    _retriever = None
    _generator = None


def get_retriever():
    """Dependency to retrieve the retriever singleton."""
    if _retriever is None:
        raise RuntimeError("Retriever not initialised")
    return _retriever


def get_generator():
    """Dependency to retrieve the generator singleton."""
    if _generator is None:
        raise RuntimeError("Generator not initialised")
    return _generator