"""Assembles the LangGraph workflow.

The graph operates on DASTState. Every node is wrapped by the DASTRuntime so
state-lifecycle, checkpointing, and logging are applied uniformly.
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from src.nodes import evaluation_node, make_reasoning_node, retrieval_node
from src.runtime import DASTRuntime
from src.state import DASTState


# Canonical execution order of nodes. The resume logic uses this to compute
# "next pending node" for human-readable logging; the graph topology below
# is the authoritative routing.
NODE_ORDER: list[str] = ["retrieval", "reasoning", "evaluation"]


def build_graph(runtime: DASTRuntime):
    builder = StateGraph(DASTState)

    reasoning_node = make_reasoning_node(runtime.checkpointer)

    builder.add_node("retrieval", runtime.wrap(retrieval_node, "retrieval"))
    builder.add_node("reasoning", runtime.wrap(reasoning_node, "reasoning"))
    builder.add_node("evaluation", runtime.wrap(evaluation_node, "evaluation"))

    builder.add_edge(START, "retrieval")
    builder.add_edge("retrieval", "reasoning")
    builder.add_edge("reasoning", "evaluation")
    builder.add_edge("evaluation", END)

    return builder.compile()
