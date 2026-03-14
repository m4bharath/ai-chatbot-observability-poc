"""
audit/audit_writer.py

Appends one JSON record per line to a flat file.
This file serves as:
  - Local human-readable audit trail
  - Source for the in-app Audit Dashboard tab
  - DT Log Monitoring ingest (OneAgent or API push)
  - Base data for Dynatrace dashboards

Record schema is defined as a Pydantic model for type safety.
"""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4

from pydantic import BaseModel, Field


# ── Record schema ─────────────────────────────────────────────────────────────

class AuditRecord(BaseModel):
    record_id:   str = Field(default_factory=lambda: str(uuid4()))
    timestamp:   str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    session_id:  str = ""
    agent:       str = ""       # "data_agent" | "chat_agent" | "router"
    event:       str = ""       # "route" | "ingest" | "retrieval" | "llm_call" | "response"
    status:      str = "ok"     # "ok" | "error"

    # File
    file_name:   Optional[str]  = None
    file_type:   Optional[str]  = None

    # Query
    user_query:       Optional[str]   = None
    query_char_count: Optional[int]   = None

    # Retrieval (chat agent)
    retrieval_top_k:      Optional[int]         = None
    retrieval_scores:     Optional[list[float]] = None
    retrieval_latency_ms: Optional[float]       = None

    # LLM
    llm_model:              Optional[str]   = None
    llm_prompt_tokens:      Optional[int]   = None
    llm_completion_tokens:  Optional[int]   = None
    llm_latency_ms:         Optional[float] = None

    # End-to-end
    response_length:  Optional[int]   = None
    total_latency_ms: Optional[float] = None

    # Error
    error_type:    Optional[str] = None
    error_message: Optional[str] = None

    # Free-form extras
    extra: Optional[dict[str, Any]] = None


# ── Writer ────────────────────────────────────────────────────────────────────

class AuditWriter:
    def __init__(self, file_path: str, enabled: bool = True):
        self.enabled  = enabled
        self.path     = Path(file_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock    = threading.Lock()

    # ── Write ──────────────────────────────────────────────────────────────

    def write(self, record: AuditRecord) -> None:
        if not self.enabled:
            return
        line = record.model_dump_json(exclude_none=True) + "\n"
        with self._lock:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line)

    def write_event(self, **kwargs: Any) -> None:
        """Convenience: pass fields as kwargs."""
        self.write(AuditRecord(**kwargs))

    # ── Read (for dashboard) ───────────────────────────────────────────────

    def read_all(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        records: list[dict] = []
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
        return records

    def clear(self) -> None:
        if self.path.exists():
            self.path.unlink()


# ── Singleton ─────────────────────────────────────────────────────────────────

_writer: Optional[AuditWriter] = None


def init_audit_writer(file_path: str, enabled: bool = True) -> AuditWriter:
    global _writer
    _writer = AuditWriter(file_path=file_path, enabled=enabled)
    return _writer


def get_audit_writer() -> AuditWriter:
    if _writer is None:
        raise RuntimeError("Call init_audit_writer() before get_audit_writer().")
    return _writer
