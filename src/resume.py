"""Resume mechanism for DAST workflows.

The strategy is deliberately simple:

    1. Ask the checkpoint store for the latest persisted state for ``thread_id``.
    2. If one exists, hand it to ``graph.invoke`` as the initial state.
       DASTRuntime.wrap() will skip every node already marked COMPLETED in
       ``state.history`` and the workflow continues from the next pending node.
    3. If no checkpoint exists, build a fresh state from the caller's factory.

There is no graph rewiring and no per-node bookkeeping in the resume layer
itself — the wrap() skip check is the single source of truth, which keeps
the design easy to reason about and works for arbitrary DAGs.
"""

from __future__ import annotations

from typing import Callable, Protocol

from src.state import DASTState, StepStatus


class _CheckpointReader(Protocol):
    """Subset of the checkpoint store used for resume."""

    def load_latest(self, thread_id: str) -> DASTState | None: ...


def last_completed_node(state: DASTState) -> str | None:
    """Return the name of the last node marked COMPLETED in history, or None."""
    for entry in reversed(state.history):
        if entry.status == StepStatus.COMPLETED:
            return entry.node
    return None


def completed_nodes(state: DASTState) -> list[str]:
    """All distinct nodes that completed at least once, in completion order."""
    seen: list[str] = []
    for entry in state.history:
        if entry.status == StepStatus.COMPLETED and entry.node not in seen:
            seen.append(entry.node)
    return seen


def next_pending_node(state: DASTState, node_order: list[str]) -> str | None:
    """First node in ``node_order`` that has not yet completed, or None."""
    done = {h.node for h in state.history if h.status == StepStatus.COMPLETED}
    for name in node_order:
        if name not in done:
            return name
    return None


def resume_or_start(
    checkpointer: _CheckpointReader,
    thread_id: str,
    fresh: Callable[[], DASTState],
) -> tuple[DASTState, str | None]:
    """Load the latest checkpoint for ``thread_id`` if any, otherwise build fresh.

    Returns ``(initial_state, last_completed_node)``. ``last_completed_node`` is
    ``None`` for fresh runs — callers can use it for logging or diagnostics.
    """
    prior = checkpointer.load_latest(thread_id)
    if prior is None:
        return fresh(), None

    if prior.thread_id != thread_id:
        # Defensive: a misconfigured store could return mismatched data.
        raise RuntimeError(
            f"checkpoint thread_id mismatch: requested {thread_id!r}, "
            f"got {prior.thread_id!r}"
        )

    # Tag the state so node bodies can detect a resumed run via step_status.
    # state.begin/complete preserve this status until the run finishes.
    prior.step_status = StepStatus.RESUMED

    return prior, last_completed_node(prior)
