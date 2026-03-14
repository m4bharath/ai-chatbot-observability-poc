"""
agents/router.py

The Router Agent sits between the UI and the two specialist agents.
It inspects the uploaded file extension and routes to:
  - DataAgent  →  CSV, XLSX, XLS
  - RAGAgent   →  PDF, TXT, DOCX, DOC

The router decision is itself a traced span so Dynatrace / Phoenix
show the full call tree:  router.route → data_agent.query (or rag_agent.query)

The router also holds state — which file is currently loaded per session —
so the UI only needs to talk to the router.
"""
from __future__ import annotations

import logging
from typing import Literal, Optional, Union

import pandas as pd
from opentelemetry import trace
from pydantic import BaseModel

from agents.data_agent import DataAgent, DataAgentResponse
from agents.rag_agent import RAGAgent, RAGAgentResponse
from audit.audit_writer import get_audit_writer
from ingestion.csv_loader import CSVLoader
from utils.config_loader import RouterConfig

log = logging.getLogger("poc.router")

AgentType  = Literal["data_agent", "rag_agent", "unknown"]
QueryResp  = Union[DataAgentResponse, RAGAgentResponse]


class RouteDecision(BaseModel):
    file_name:  str
    file_ext:   str
    agent_type: AgentType
    reason:     str


class RouterAgent:
    def __init__(
        self,
        router_cfg:  RouterConfig,
        data_agent:  DataAgent,
        rag_agent:   RAGAgent,
    ):
        self.cfg        = router_cfg
        self.data_agent = data_agent
        self.rag_agent  = rag_agent
        self._csv_loader = CSVLoader()
        self._active_agent: AgentType = "unknown"
        self._active_file:  str       = ""

    # ── Routing logic ──────────────────────────────────────────────────────

    def _decide(self, file_name: str) -> AgentType:
        ext = file_name.rsplit(".", 1)[-1].lower()
        if ext in self.cfg.data_extensions:
            return "data_agent"
        if ext in self.cfg.chat_extensions:
            return "rag_agent"
        return "unknown"

    # ── File ingest ────────────────────────────────────────────────────────

    def ingest_file(
        self,
        file_bytes:  bytes,
        file_name:   str,
        session_id:  str = "",
    ) -> RouteDecision:
        tracer = trace.get_tracer("poc.router")

        with tracer.start_as_current_span("router.ingest_file") as span:
            agent_type = self._decide(file_name)
            ext        = file_name.rsplit(".", 1)[-1].lower()

            span.set_attribute("router.file_name",  file_name)
            span.set_attribute("router.file_ext",   ext)
            span.set_attribute("router.agent_type", agent_type)
            span.set_attribute("session.id",         session_id)

            if agent_type == "unknown":
                raise ValueError(
                    f"Unsupported file type '.{ext}'. "
                    f"Supported: {self.cfg.data_extensions + self.cfg.chat_extensions}"
                )

            if agent_type == "data_agent":
                df, _ = self._csv_loader.load(file_bytes, file_name)
                self.data_agent.load(df, file_name)
                reason = f"Extension '.{ext}' → tabular data agent (pandas)"
            else:
                n_chunks = self.rag_agent.ingest(file_bytes, file_name)
                reason   = f"Extension '.{ext}' → RAG agent ({n_chunks} chunks indexed)"

            self._active_agent = agent_type
            self._active_file  = file_name

            decision = RouteDecision(
                file_name=file_name,
                file_ext=ext,
                agent_type=agent_type,
                reason=reason,
            )

            get_audit_writer().write_event(
                session_id=session_id,
                agent="router",
                event="route",
                file_name=file_name,
                file_type=ext,
                extra={"routed_to": agent_type, "reason": reason},
            )
            log.info(f"Router → {agent_type} | '{file_name}'")
            return decision

    # ── Query dispatch ─────────────────────────────────────────────────────

    def query(self, user_query: str, session_id: str = "") -> QueryResp:
        tracer = trace.get_tracer("poc.router")

        with tracer.start_as_current_span("router.query") as span:
            span.set_attribute("router.active_agent", self._active_agent)
            span.set_attribute("session.id",           session_id)
            span.set_attribute("query.text",            user_query[:200])

            if self._active_agent == "unknown":
                raise RuntimeError("No file loaded. Please upload a file first.")

            if self._active_agent == "data_agent":
                return self.data_agent.query(user_query, session_id=session_id)
            else:
                return self.rag_agent.query(user_query, session_id=session_id)

    @property
    def active_agent(self) -> AgentType:
        return self._active_agent

    @property
    def active_file(self) -> str:
        return self._active_file
