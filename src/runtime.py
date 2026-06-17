"""Runtime layer for DAST workflows.

Centralizes the cross-cutting concerns that have to run around every node:
state lifecycle (current_node / step_status / history), checkpoint persistence,
structured logging, and uniform error handling. Node functions stay focused on
their own work — the runtime owns the orchestration plumbing.
"""

from __future__ import annotations

import logging
from typing import Callable

from src.checkpoint import CheckpointManager
from src.state import DASTState, StepStatus


NodeFn = Callable[[DASTState], DASTState]


class DASTRuntime:
    """Lifecycle hooks invoked around every node execution."""

    def __init__(
        self,
        checkpointer: CheckpointManager,
        logger: logging.Logger | None = None,
    ) -> None:
        self._checkpointer = checkpointer
        self._log = logger or logging.getLogger("dast.runtime")

    @property
    def checkpointer(self) -> CheckpointManager:
        """Expose the checkpoint store so node factories can persist state."""
        return self._checkpointer

    # ---------- hooks ----------

    def before_node_execution(
        self, node_name: str, state: DASTState
    ) -> DASTState:
        """Mark the node as running and log the entry."""
        state.begin(node_name)
        self._log.info(
            "node.start thread=%s node=%s", state.thread_id, node_name
        )
        return state

    def after_node_execution(
        self, node_name: str, state: DASTState
    ) -> DASTState:
        """Record completion, persist a checkpoint, and log the exit."""
        state.complete(node_name)
        self._checkpointer.save(state)
        self._log.info(
            "node.end thread=%s node=%s history=%d",
            state.thread_id,
            node_name,
            len(state.history),
        )
        return state

    def on_error(
        self, node_name: str, error: Exception, state: DASTState
    ) -> DASTState:
        """Record the failure, persist it, and log the traceback."""
        state.fail(node_name, str(error))
        self._checkpointer.save(state)
        self._log.exception(
            "node.error thread=%s node=%s error=%s",
            state.thread_id,
            node_name,
            error,
        )
        return state

    # ---------- composition ----------

    def wrap(self, node: NodeFn, node_name: str) -> NodeFn:
        """Return ``node`` wrapped with all three lifecycle hooks.

        On success: before -> node -> after.
        On failure: before -> node (raises) -> on_error -> re-raise.
        On resume:  if the node already appears in state.history with status
                    COMPLETED, the body is skipped and state is passed through
                    unchanged. This is what makes recovery from a checkpoint
                    safe — completed work is never re-executed.
        """

        def runner(state: DASTState) -> DASTState:
            if self._already_completed(node_name, state):
                self._log.info(
                    "Skipping node %s (already completed) [thread=%s]",
                    node_name,
                    state.thread_id,
                )
                return state

            self.before_node_execution(node_name, state)
            try:
                state = node(state)
            except Exception as exc:  # noqa: BLE001
                self.on_error(node_name, exc, state)
                raise
            return self.after_node_execution(node_name, state)

        runner.__name__ = f"{node_name}__wrapped"
        return runner

    @staticmethod
    def _already_completed(node_name: str, state: DASTState) -> bool:
        return any(
            entry.node == node_name and entry.status == StepStatus.COMPLETED
            for entry in state.history
        )
