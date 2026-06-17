# DAST: Dynamic Agentic State Management

Dynamic Agentic State Management for Fault-Tolerant LangGraph-Based Workflows

A LangGraph-based framework for fault-tolerant AI workflows with retrieval and
multi-model evaluation. Uses a custom PostgreSQL checkpoint backend instead of
LangGraph's built-in checkpointers.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                # then fill in values
```

## Run

```bash
python main.py
```

## Structure

```
src/
  config.py           # env loading
  state.py            # Pydantic state schema
  graph.py            # LangGraph workflow assembly
  nodes/              # individual node implementations
  checkpoint/         # custom PostgreSQL checkpointer
```

## Current Status

Phase 1:
- LangGraph workflow
- PostgreSQL checkpointing
- Crash simulation
- Resume execution

## Future Work

- Node snapshots
- Code impact analysis
- Evaluation metrics

