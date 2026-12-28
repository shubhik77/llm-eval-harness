"""SQLite persistence layer for evaluation runs and case-level results."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
from typing import List, Optional, Union

from llm_eval.datasets.schemas import EvalRunResult


class EvalRunStore:
    """Lightweight SQLite store for persisting and querying EvalRunResult artifacts."""

    def __init__(self, db_path: Union[str, Path] = ".llmeval/runs.db") -> None:
        self.db_path = Path(db_path)
        self._initialized = False

    def _connect(self) -> sqlite3.Connection:
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _ensure_schema(self) -> None:
        if self._initialized:
            return
        self._init_schema()
        self._initialized = True

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS eval_runs (
                    run_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    dataset_name TEXT NOT NULL,
                    dataset_version TEXT NOT NULL,
                    dataset_fingerprint TEXT NOT NULL,
                    target_name TEXT NOT NULL,
                    suite TEXT NOT NULL,
                    pass_rate REAL NOT NULL,
                    total_cases INTEGER NOT NULL,
                    p95_latency_ms REAL NOT NULL,
                    total_cost_usd REAL NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_eval_runs_created_at
                ON eval_runs (created_at DESC)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_eval_runs_dataset_target
                ON eval_runs (dataset_name, target_name)
                """
            )
            conn.commit()

    def save_run(self, run: EvalRunResult) -> str:
        """Persist an EvalRunResult and return its run_id."""
        self._ensure_schema()
        payload = run.model_dump_json()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO eval_runs (
                    run_id,
                    created_at,
                    dataset_name,
                    dataset_version,
                    dataset_fingerprint,
                    target_name,
                    suite,
                    pass_rate,
                    total_cases,
                    p95_latency_ms,
                    total_cost_usd,
                    payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run.run_id,
                    run.created_at.isoformat(),
                    run.dataset_name,
                    run.dataset_version,
                    run.dataset_fingerprint,
                    run.target_name,
                    run.suite,
                    run.summary.pass_rate,
                    run.summary.total_cases,
                    run.summary.p95_latency_ms,
                    run.summary.total_cost_usd,
                    payload,
                ),
            )
            conn.commit()
        return run.run_id

    def get_run(self, run_id: str) -> Optional[EvalRunResult]:
        """Load a complete EvalRunResult by run_id, or None if not found."""
        self._ensure_schema()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM eval_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        if row is None:
            return None
        return EvalRunResult.model_validate_json(row["payload_json"])

    def list_runs(
        self,
        dataset_name: Optional[str] = None,
        target_name: Optional[str] = None,
        limit: int = 50,
    ) -> List[EvalRunResult]:
        """List stored runs ordered newest-first with optional filters."""
        self._ensure_schema()
        clauses: List[str] = []
        params: List[object] = []
        if dataset_name:
            clauses.append("dataset_name = ?")
            params.append(dataset_name)
        if target_name:
            clauses.append("target_name = ?")
            params.append(target_name)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT payload_json FROM eval_runs {where_sql} ORDER BY created_at DESC LIMIT ?"
        params.append(limit)

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [EvalRunResult.model_validate_json(r["payload_json"]) for r in rows]

    def delete_run(self, run_id: str) -> bool:
        """Delete a stored run by ID. Returns True if a row was removed."""
        self._ensure_schema()
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM eval_runs WHERE run_id = ?", (run_id,))
            conn.commit()
        return cursor.rowcount > 0
