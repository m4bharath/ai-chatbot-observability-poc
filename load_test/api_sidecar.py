"""
load_test/api_sidecar.py

FastAPI sidecar — exposes REST endpoints so Locust can load-test
the agents directly without the Streamlit WebSocket layer.

Run: uvicorn load_test.api_sidecar:app --port 8502
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from agents.data_agent import DataAgent
from agents.rag_agent import RAGAgent
from agents.router import RouterAgent
from audit.audit_writer import init_audit_writer
from llm.llm_client import LLMClient
from observability.dynatrace_logger import init_dt_logger
from observability.phoenix_tracer import setup_logging, setup_tracing
from utils.config_loader import load_config
from vectorstore.redis_store import _EmbeddingsHelper, build_vector_store

cfg = load_config()
setup_logging(cfg)
setup_tracing(cfg)
init_audit_writer(cfg.audit.file_path, cfg.audit.enabled)
init_dt_logger(cfg)

llm        = LLMClient(cfg.llm)
embeddings = _EmbeddingsHelper(cfg.embeddings, cfg.llm)
vs         = build_vector_store(cfg.vector_store)
data_agent = DataAgent(cfg, llm)
rag_agent  = RAGAgent(cfg, llm, embeddings, vs)
router     = RouterAgent(cfg.router, data_agent, rag_agent)

app = FastAPI(title="Chatbot PoC — Load Test Sidecar")


class QueryRequest(BaseModel):
    query:      str
    session_id: str = "load_test"


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/api/rag")
async def rag_query(req: QueryRequest):
    try:
        resp = rag_agent.query(req.query, session_id=req.session_id)
        return {
            "answer":            resp.answer[:500],
            "total_latency_ms":  resp.total_latency_ms,
            "retrieval_ms":      resp.retrieval_latency_ms,
            "llm_ms":            resp.llm_latency_ms,
            "prompt_tokens":     resp.prompt_tokens,
            "completion_tokens": resp.completion_tokens,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/data")
async def data_query(req: QueryRequest):
    try:
        if data_agent._df is None:
            return {"answer": "No data loaded for load test.", "total_latency_ms": 0}
        resp = data_agent.query(req.query, session_id=req.session_id)
        return {
            "answer":            resp.answer[:500],
            "total_latency_ms":  resp.total_latency_ms,
            "llm_ms":            resp.llm_latency_ms,
            "prompt_tokens":     resp.prompt_tokens,
            "completion_tokens": resp.completion_tokens,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
