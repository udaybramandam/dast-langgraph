"""PostgreSQL-backed checkpoint manager for DAST workflows.

Append-only design: every node execution inserts a new row, so the full trace
for a thread is always reconstructable. ``load_latest`` is one index seek.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from typing import Any, Iterator

import psycopg

from src.state import DASTState


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS checkpoints (
    id          BIGSERIAL    PRIMARY KEY,
    thread_id   TEXT         NOT NULL,
    node_name   TEXT         NOT NULL,
    state       JSONB        NOT NULL,
    created_at  TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);

-- Composite index: every "latest checkpoint for thread" query is one seek.
-- BIGSERIAL id is monotonic, so ordering by id DESC matches insertion order.
CREATE INDEX IF NOT EXISTS checkpoints_thread_id_idx
    ON checkpoints (thread_id, id DESC);
"""


class CheckpointManager:
    """Append-only PostgreSQL checkpoint store for DAST workflows."""

    def __init__(self, dsn: str) -> None:
        self._dsn = dsn

    # ---------- lifecycle ----------

    def setup(self) -> None:
        """Create the checkpoints table and index if they don't exist."""
        with self._connect() as conn:
            conn.execute(SCHEMA_SQL)

    @contextmanager
    def _connect(self) -> Iterator[psycopg.Connection]:
        with psycopg.connect(self._dsn, autocommit=True) as conn:
            yield conn

    # ---------- writes ----------

    def save(self, state: DASTState) -> int:
        """Append a checkpoint row. Returns the new row's id."""
        payload = json.dumps(state.model_dump(mode="json"))
        try:
            with self._connect() as conn:
                row = conn.execute(
                    """
                    INSERT INTO checkpoints (thread_id, node_name, state)
                    VALUES (%s, %s, %s)
                    RETURNING id
                    """,
                    (state.thread_id, state.current_node, payload),
                ).fetchone()
                conn.commit()
            return row[0]
        except Exception as e:
            print("DEBUG: SAVE EXCEPTION:", type(e).__name__, str(e))
            raise

    # ---------- reads ----------

    def load_latest(self, thread_id: str) -> DASTState | None:
        """Return the most recent checkpoint for a thread, or None."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT state FROM checkpoints
                WHERE thread_id = %s
                ORDER BY id DESC
                LIMIT 1
                """,
                (thread_id,),
            ).fetchone()
        if not row:
            return None
        return DASTState.model_validate(row[0])

    def history(self, thread_id: str) -> list[dict[str, Any]]:
        """Return the full ordered checkpoint trail for a thread."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, node_name, state, created_at
                FROM checkpoints
                WHERE thread_id = %s
                ORDER BY id ASC
                """,
                (thread_id,),
            ).fetchall()
        return [
            {
                "id": r[0],
                "node_name": r[1],
                "state": r[2],
                "created_at": r[3],
            }
            for r in rows
        ]
