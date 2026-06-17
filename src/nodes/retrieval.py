"""Retrieval node: fetches relevant context for the current query.

Pure node body — state lifecycle (current_node, step_status, history) and
persistence are handled by DASTRuntime; this function just does the work.
"""

from __future__ import annotations

from src.state import DASTState


def retrieval_node(state: DASTState) -> DASTState:
    query = state.data.get("query", "")
    # TODO: replace with a real retriever (FAISS, Chroma, BM25, ...)
    state.data["retrieved"] = []
    _ = query
    return state
