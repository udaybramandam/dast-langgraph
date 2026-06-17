"""End-to-end DAST demo with crash + resume.

Three mock nodes — extract_keywords, fetch_data, summarize — wired through a
LangGraph StateGraph and the DASTRuntime. A file-based checkpoint store
persists state across process restarts so we can demonstrate fault tolerance:

    # First run: simulate a crash mid-fetch_data
    DAST_CRASH=1 python -m examples.simple_workflow --thread-id demo-1

    # Second run with the same thread_id: resumes from the checkpoint
    python -m examples.simple_workflow --thread-id demo-1

On resume, DASTRuntime.wrap() inspects state.history and skips any node that
already completed, so node 1 is not re-executed.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from langgraph.graph import END, START, StateGraph

from src.runtime import DASTRuntime
from src.state import DASTState


# ---- file-based checkpoint store (survives process exit) ------------------


class FileCheckpointer:
    """Append-only JSONL checkpoint store, one file per thread_id.

    Drop-in replacement for CheckpointManager.save / .load_latest. Lives here
    rather than in src/ because it's demo infrastructure — the production
    path is the Postgres-backed CheckpointManager.
    """

    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def setup(self) -> None:  # parity with CheckpointManager
        return None

    def _path(self, thread_id: str) -> Path:
        return self.root / f"{thread_id}.jsonl"

    def save(self, state: DASTState) -> int:
        line = json.dumps(
            {
                "thread_id": state.thread_id,
                "node_name": state.current_node,
                "state": state.model_dump(mode="json"),
            }
        )
        path = self._path(state.thread_id)
        with path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        return self._count(state.thread_id)

    def load_latest(self, thread_id: str) -> DASTState | None:
        path = self._path(thread_id)
        if not path.exists():
            return None
        last: dict[str, Any] | None = None
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    last = json.loads(line)
        if last is None:
            return None
        return DASTState.model_validate(last["state"])

    def _count(self, thread_id: str) -> int:
        path = self._path(thread_id)
        if not path.exists():
            return 0
        with path.open("r", encoding="utf-8") as f:
            return sum(1 for _ in f)


# ---- nodes ----------------------------------------------------------------


def extract_keywords(state: DASTState) -> DASTState:
    text = state.data.get("query", "")
    keywords = [w.strip(".,!?") for w in text.lower().split() if len(w) > 3]
    state.data["keywords"] = keywords
    print(f"  [extract_keywords] keywords -> {keywords}")
    return state


def fetch_data(state: DASTState) -> DASTState:
    """Simulate per-keyword fetches; optionally crash midway."""
    keywords = state.data.get("keywords", [])
    crash_enabled = os.getenv("DAST_CRASH") == "1"
    crash_at = max(1, len(keywords) // 2)
    print(f"  [fetch_data] starting fetch for {len(keywords)} keyword(s)...")

    fetched: list[dict[str, Any]] = []
    for i, kw in enumerate(keywords):
        time.sleep(0.1)
        fetched.append({"keyword": kw, "hits": 42 + i})
        print(f"  [fetch_data]   {i + 1}/{len(keywords)} fetched: {kw}")

        if crash_enabled and i == crash_at:
            print("  [fetch_data] >>> SIMULATED CRASH: sys.exit(1) <<<")
            print("  [fetch_data] in-memory partial results will be LOST.")
            sys.exit(1)

    state.data["fetched"] = fetched
    return state


def summarize(state: DASTState) -> DASTState:
    fetched = state.data.get("fetched", [])
    total = sum(item["hits"] for item in fetched)
    summary = f"Found {total} hits across {len(fetched)} keyword(s)."
    state.data["summary"] = summary
    print(f"  [summarize] {summary}")
    return state


# ---- graph ----------------------------------------------------------------


def build_simple_graph(runtime: DASTRuntime):
    g = StateGraph(DASTState)
    g.add_node("extract_keywords", runtime.wrap(extract_keywords, "extract_keywords"))
    g.add_node("fetch_data",       runtime.wrap(fetch_data,       "fetch_data"))
    g.add_node("summarize",        runtime.wrap(summarize,        "summarize"))
    g.add_edge(START, "extract_keywords")
    g.add_edge("extract_keywords", "fetch_data")
    g.add_edge("fetch_data", "summarize")
    g.add_edge("summarize", END)
    return g.compile()


# ---- entry point ----------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--thread-id",
        default=os.getenv("DAST_THREAD_ID") or str(uuid.uuid4()),
        help="Reuse the same thread_id across runs to trigger resume.",
    )
    parser.add_argument(
        "--store",
        default=".dast-checkpoints",
        help="Directory where the file-based checkpointer persists state.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s :: %(message)s",
    )

    checkpointer = FileCheckpointer(Path(args.store))
    runtime = DASTRuntime(checkpointer)
    graph = build_simple_graph(runtime)

    print(f"=== thread_id: {args.thread_id} ===")
    prior = checkpointer.load_latest(args.thread_id)

    if prior is not None:
        completed = [h.node for h in prior.history]
        print(
            f"=== resuming: {len(completed)} completed step(s) found in checkpoint "
            f"-> {completed} ==="
        )
        initial = prior
    else:
        print("=== starting fresh ===")
        initial = DASTState(
            thread_id=args.thread_id,
            data={"query": "dynamic agentic state management with langgraph"},
        )

    print("\n=== execution flow ===")
    final = DASTState.model_validate(graph.invoke(initial))

    print("\n=== history ===")
    for i, entry in enumerate(final.history, start=1):
        ts = entry.timestamp.isoformat(timespec="seconds")
        print(f"  {i}. {entry.node:<18} {entry.status.value:<10} @ {ts}")

    print(f"\n=== final summary ===\n  {final.data.get('summary')}")


if __name__ == "__main__":
    main()
