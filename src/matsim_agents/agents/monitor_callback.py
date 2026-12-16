##############################################################################
# Copyright (c) 2026, Oak Ridge National Laboratory                          #
# All rights reserved.                                                       #
#                                                                            #
# This file is part of MATSIM-AGENTS and is distributed under a BSD 3-clause #
# license. For the licensing terms see the LICENSE file in the top-level     #
# directory.                                                                 #
#                                                                            #
# SPDX-License-Identifier: BSD-3-Clause                                      #
##############################################################################

"""LangChain callback that reports each graph node as an agent step to the campaign monitor."""

from __future__ import annotations

import time
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler

from matsim_agents.core import monitor

_REASONING_CHARS = 2000


class MonitorCallback(BaseCallbackHandler):
    """Reports graph nodes as agent steps and each LLM reply as ``agent.reasoning``."""

    def __init__(self) -> None:
        self._steps: dict[UUID, str] = {}
        self._llm_started: dict[UUID, tuple[str | None, float]] = {}

    def on_chain_start(
        self,
        serialized: dict[str, Any] | None,
        inputs: Any,
        *,
        run_id: UUID,
        metadata: dict[str, Any] | None = None,
        name: str | None = None,
        **kwargs: Any,
    ) -> None:
        node = (metadata or {}).get("langgraph_node")
        # Runs nested in a node inherit its metadata; only the node's own run carries its name.
        if not node or name != node:
            return
        self._steps[run_id] = node
        monitor.emit(
            "agent.step.start",
            source=node,
            agent=node,
            step=node,
            superstep=(metadata or {}).get("langgraph_step"),
        )

    def _end(self, run_id: UUID, status: str, error: str | None = None) -> None:
        node = self._steps.pop(run_id, None)
        if node is not None:
            monitor.emit(
                "agent.step.end", source=node, agent=node, step=node, status=status, error=error
            )

    def on_chain_end(self, outputs: Any, *, run_id: UUID, **kwargs: Any) -> None:
        self._end(run_id, "ok")

    def on_chain_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._end(run_id, "error", repr(error))

    def on_chat_model_start(
        self,
        serialized: dict[str, Any] | None,
        messages: Any,
        *,
        run_id: UUID,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self._llm_started[run_id] = ((metadata or {}).get("langgraph_node"), time.time())

    def on_llm_end(self, response: Any, *, run_id: UUID, **kwargs: Any) -> None:
        if run_id not in self._llm_started:
            return
        node, started = self._llm_started.pop(run_id)
        try:
            message = response.generations[0][0].message
        except (AttributeError, IndexError):
            return
        content = message.content
        usage = getattr(message, "usage_metadata", None) or {}
        monitor.emit(
            "agent.reasoning",
            source=node or monitor.DEFAULT_SOURCE,
            agent=node,
            step=node,
            text=(content if isinstance(content, str) else str(content))[:_REASONING_CHARS],
            tokens_in=usage.get("input_tokens"),
            tokens_out=usage.get("output_tokens"),
            seconds=round(time.time() - started, 2),
        )

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._llm_started.pop(run_id, None)


def monitor_callbacks() -> list[BaseCallbackHandler]:
    """One :class:`MonitorCallback` when a monitor is configured, otherwise none."""
    return [MonitorCallback()] if monitor.enabled() else []


__all__ = ["MonitorCallback", "monitor_callbacks"]
