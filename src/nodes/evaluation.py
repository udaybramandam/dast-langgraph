"""Evaluation node: scores the draft answer across multiple models."""

from __future__ import annotations

from src.state import DASTState


def evaluation_node(state: DASTState) -> DASTState:
    # TODO: query multiple models and aggregate their judgements
    state.data["evaluations"] = []
    state.data["final_answer"] = state.data.get("draft_answer", "")
    return state
