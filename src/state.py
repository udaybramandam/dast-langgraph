"""Pydantic state schema for the DAST LangGraph workflow.

The state is the single object that flows between nodes. Keep it small,
JSON-serializable, and easy to extend — extra fields go inside ``data``
rather than as new top-level attributes unless they're truly core.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class StepStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    RESUMED = "resumed"      # set by the resume mechanism for the duration of a resumed run
    COMPLETED = "completed"
    FAILED = "failed"


class HistoryEntry(BaseModel):
    """A single completed (or failed) step in the workflow trace."""

    node: str
    status: StepStatus
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    note: str | None = None


class DASTState(BaseModel):
    """The state object passed between LangGraph nodes."""

    # Identity
    thread_id: str

    # Execution position
    current_node: str = ""
    step_status: StepStatus = StepStatus.PENDING

    # Working memory — intermediate results from each node go here.
    data: dict[str, Any] = Field(default_factory=dict)

    # Audit trail — every node appends an entry when it finishes.
    history: list[HistoryEntry] = Field(default_factory=list)

    model_config = {"validate_assignment": True}

    # ---------- helpers ----------

    def begin(self, node: str) -> None:
        """Mark the start of a node's execution.

        If ``step_status`` is RESUMED we preserve it so the rest of the run
        can detect it's a resumption. Otherwise we transition to RUNNING.
        """
        self.current_node = node
        if self.step_status != StepStatus.RESUMED:
            self.step_status = StepStatus.RUNNING

    def complete(self, node: str, note: str | None = None) -> None:
        """Mark a node as finished and append it to history.

        RESUMED is preserved on ``step_status`` until the run ends — history
        is the source of truth for which nodes have actually completed.
        """
        self.history.append(
            HistoryEntry(node=node, status=StepStatus.COMPLETED, note=note)
        )
        if self.step_status != StepStatus.RESUMED:
            self.step_status = StepStatus.COMPLETED

    def fail(self, node: str, error: str) -> None:
        """Mark a node as failed and append it to history."""
        self.history.append(
            HistoryEntry(node=node, status=StepStatus.FAILED, note=error)
        )
        self.step_status = StepStatus.FAILED
