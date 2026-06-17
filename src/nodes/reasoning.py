"""Reasoning node — with a deterministic simulated crash for fault-tolerance demos.

On a fresh run, the node persists a FAILED checkpoint and exits the process.
On a resumed run (``step_status == RESUMED``) the crash is skipped and the
normal reasoning logic runs to completion.

Built as a factory so the checkpointer can be injected — the node needs to
persist its own FAILED checkpoint *before* sys.exit, which the runtime can't
do for us (sys.exit raises BaseException, not Exception).
"""

from __future__ import annotations

import logging
import sys
from typing import Callable

from src.checkpoint import CheckpointManager
from src.state import DASTState, StepStatus

log = logging.getLogger("dast.nodes.reasoning")

NodeFn = Callable[[DASTState], DASTState]


def make_reasoning_node(checkpointer: CheckpointManager) -> NodeFn:
    """Return a reasoning node bound to ``checkpointer``."""

    def reasoning_node(state: DASTState) -> DASTState:
        # Simulated crash: only on fresh runs at this node, never on resume.
        if (
            state.current_node == "reasoning"
            and state.step_status != StepStatus.RESUMED
        ):
            state.step_status = StepStatus.FAILED
            checkpointer.save(state)  # ensure failure is durable before exit
            log.error("Simulated crash at reasoning node")
            sys.exit(1)

        # Normal reasoning logic (replace with your real implementation).
        # TODO: call an LLM with state.data['query'] + state.data['retrieved']
        state.data["draft_answer"] = ""
        return state

    return reasoning_node
