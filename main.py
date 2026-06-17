"""Entry point for running a DAST workflow.

On startup:
  1. Connect to the checkpoint store.
  2. If a checkpoint exists for ``thread_id``: load it, identify the last
     completed node from history, mark step_status as RESUMED, and resume
     from the next pending node. Already-completed nodes are skipped inside
     DASTRuntime.wrap().
  3. Otherwise: start a fresh run.
"""

from __future__ import annotations

import logging
import uuid

from src.checkpoint import CheckpointManager
from src.config import settings
from src.graph import NODE_ORDER, build_graph
from src.resume import completed_nodes, next_pending_node, resume_or_start
from src.runtime import DASTRuntime
from src.state import DASTState


log = logging.getLogger("dast.main")


def run(query: str, thread_id: str | None = None) -> DASTState:
    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s %(levelname)s %(name)s :: %(message)s",
    )

    tid = thread_id or str(uuid.uuid4())

    # 1. checkpoint store
    checkpointer = CheckpointManager(settings.postgres_url)
    checkpointer.setup()

    runtime = DASTRuntime(checkpointer)
    graph = build_graph(runtime)

    # 2. resume-or-fresh decision (resume_or_start tags loaded state RESUMED)
    initial, last_node = resume_or_start(
        checkpointer,
        thread_id=tid,
        fresh=lambda: DASTState(thread_id=tid, data={"query": query}),
    )

    if last_node is None:
        log.info("Starting fresh run [thread=%s]", tid)
    else:
        nxt = next_pending_node(initial, NODE_ORDER)
        done = completed_nodes(initial)
        log.info(
            "Checkpoint found: %d completed node(s) -> %s [thread=%s]",
            len(done), done, tid,
        )
        log.info("Last completed node: %s", last_node)
        if nxt is None:
            log.info("All nodes already completed; nothing to resume [thread=%s]", tid)
        else:
            log.info("Resuming from node %s [thread=%s]", nxt, tid)

    # 3. invoke — wrap() will log a "Skipping node X (already completed)"
    #    line for every completed node it short-circuits.
    result = graph.invoke(initial)
    return DASTState.model_validate(result)


if __name__ == "__main__":
    #state = run("What is dynamic agentic state management?")
    state = run("What is dynamic agentic state management?",thread_id="772031b1-c168-4e91-b4d3-8d8a2fa017f3")
    print(state.model_dump_json(indent=2))
