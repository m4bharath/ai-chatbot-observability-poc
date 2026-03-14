"""
agents/data_agent.py

Handles structured tabular data (CSV / XLSX).
Pipeline:  load file → pandas DataFrame → build context slice → LLM → response
No vector embedding — data stays in DataFrame form.
"""
from __future__ import annotations

import logging
import time
from typing import Optional

import pandas as pd
from opentelemetry import trace
from pydantic import BaseModel

from audit.audit_writer import get_audit_writer
from llm.llm_client import LLMClient
from utils.config_loader import Config

log = logging.getLogger("poc.data_agent")

_SYSTEM_PROMPT = """You are a precise data analyst assistant.
You are given a sample of tabular data and a user question.
Answer the question accurately and concisely using only the data provided.
If the question cannot be answered from the data, say so clearly.
Never invent numbers. Format numeric results clearly."""


class DataAgentResponse(BaseModel):
    answer:            str
    rows_used:         int
    total_rows:        int
    columns:           list[str]
    total_latency_ms:  float
    llm_latency_ms:    float
    prompt_tokens:     int = 0
    completion_tokens: int = 0


class DataAgent:
    def __init__(self, cfg: Config, llm: LLMClient):
        self.cfg       = cfg
        self.llm       = llm
        self._df:       Optional[pd.DataFrame] = None
        self._file_name: str = ""

    # ── Ingest ─────────────────────────────────────────────────────────────

    def load(self, df: pd.DataFrame, file_name: str) -> None:
        """Accept a pre-loaded DataFrame from the router."""
        self._df        = df
        self._file_name = file_name
        log.info(f"DataAgent loaded '{file_name}': {len(df)} rows × {len(df.columns)} cols")

    # ── Query ──────────────────────────────────────────────────────────────

    def query(self, user_query: str, session_id: str = "") -> DataAgentResponse:
        if self._df is None:
            raise RuntimeError("No data loaded. Upload a CSV/XLSX first.")

        tracer = trace.get_tracer("poc.data_agent")
        t_total = time.perf_counter()

        with tracer.start_as_current_span("data_agent.query") as span:
            span.set_attribute("session.id",       session_id)
            span.set_attribute("query.text",        user_query[:300])
            span.set_attribute("dataframe.rows",    len(self._df))
            span.set_attribute("dataframe.cols",    len(self._df.columns))

            cfg_da = self.cfg.data_agent
            df     = self._df
            max_r  = cfg_da.max_rows_in_prompt

            # Build sample
            if len(df) > max_r and cfg_da.sample_rows_on_large:
                sample = df.sample(n=max_r, random_state=42)
                note   = f"(Sampled {max_r} of {len(df)} rows)"
            else:
                sample = df.head(max_r)
                note   = f"(First {min(max_r, len(df))} of {len(df)} rows)"

            schema = "\n".join(f"  {c}: {t}" for c, t in df.dtypes.items())
            data_s = sample.to_string(index=False, max_cols=30)
            stats  = df.describe(include="all").to_string()

            context = (
                f"File: {self._file_name}\n"
                f"Schema:\n{schema}\n\n"
                f"Data {note}:\n{data_s}\n\n"
                f"Summary statistics:\n{stats}"
            )
            user_msg = f"Data context:\n{context}\n\nQuestion: {user_query}"
            span.set_attribute("context.length", len(context))

            # LLM call
            llm_resp = self.llm.complete(
                system_prompt=_SYSTEM_PROMPT,
                user_message=user_msg,
                session_id=session_id,
                span_name="data_agent.llm_call",
            )

            total_ms = (time.perf_counter() - t_total) * 1000
            span.set_attribute("total_latency_ms", round(total_ms, 2))

            # Audit
            get_audit_writer().write_event(
                session_id=session_id,
                agent="data_agent",
                event="response",
                file_name=self._file_name,
                user_query=user_query,
                llm_model=llm_resp.model,
                llm_prompt_tokens=llm_resp.prompt_tokens,
                llm_completion_tokens=llm_resp.completion_tokens,
                llm_latency_ms=round(llm_resp.latency_ms, 2),
                total_latency_ms=round(total_ms, 2),
                response_length=len(llm_resp.content),
            )

            return DataAgentResponse(
                answer=llm_resp.content,
                rows_used=len(sample),
                total_rows=len(df),
                columns=list(df.columns),
                total_latency_ms=round(total_ms, 2),
                llm_latency_ms=round(llm_resp.latency_ms, 2),
                prompt_tokens=llm_resp.prompt_tokens,
                completion_tokens=llm_resp.completion_tokens,
            )
