"""Langfuse callback handler for LangGraph tracing.

Creates a Langfuse CallbackHandler that attaches to LangChain/LangGraph
invocations, streaming all LLM calls, tool calls, and chain events to Langfuse.
"""

from __future__ import annotations

import logging
from typing import Any

from self_deep_agents.config.models import LangfuseConfig

logger = logging.getLogger(__name__)


def create_langfuse_handler(
    config: LangfuseConfig,
    session_id: str | None = None,
    user_id: str | None = None,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> Any | None:
    """Create a Langfuse CallbackHandler for LangChain/LangGraph.

    Returns None if Langfuse is disabled or unavailable, so callers
    can safely filter it out of the callbacks list.

    Args:
        config: Langfuse configuration (keys, host, enabled flag).
        session_id: Optional session ID for grouping traces.
        user_id: Optional user ID for attribution.
        tags: Optional tags for filtering in Langfuse UI.
        metadata: Optional metadata dict attached to the trace.

    Returns:
        A CallbackHandler instance, or None if disabled/unavailable.
    """
    if not config.enabled:
        logger.debug("Langfuse tracing disabled")
        return None

    try:
        from langfuse.callback import CallbackHandler

        handler = CallbackHandler(
            public_key=config.public_key,
            secret_key=config.secret_key,
            host=config.host,
            session_id=session_id,
            user_id=user_id,
            tags=tags or [],
            metadata=metadata or {},
        )
        logger.info("Langfuse handler created (host=%s)", config.host)
        return handler

    except ImportError:
        logger.warning("langfuse package not installed, tracing disabled")
        return None
    except Exception as e:
        logger.warning("Failed to create Langfuse handler: %s", e)
        return None
