"""
agents/rag_agent.py

RAG pipeline for PDF / TXT / DOCX documents.

Ingest pipeline:
  DocumentLoader → Chunker → EmbeddingsHelper → VectorStore (Redis / ChromaDB)

Query pipeline:
  embed_query → vectorstore.search (nearest chunks) → LLM → response

Every step is an OTel span — visible end-to-end in Phoenix and Dynatrace.
"""
from __future__ import annotations

import logging
import time

from opentelemetry import trace
from pydantic import BaseModel

from audit.audit_writer import get_audit_writer
from ingestion.chunker import Chunker
from ingestion.pdf_loader import DocumentLoader
from llm.llm_client import LLMClient
from vectorstore.redis_store import SearchResult, VectorStore, _EmbeddingsHelper
from utils.config_loader import Config

log = logging.getLogger("poc.rag_agent")

_SYSTEM_PROMPT = """You are a helpful document assistant.
Answer the user's question using ONLY the provided document excerpts.
If the excerpts do not contain enough information, state that clearly.
Briefly cite the relevant excerpts that support your answer.
Be concise and factually accurate."""


class RAGAgentResponse(BaseModel):
    answer:            str
    sources:           list[SearchResult]
    chunks_indexed:    int
    total_latency_ms:  float
    retrieval_latency_ms: float
    llm_latency_ms:    float
    prompt_tokens:     int = 0
    completion_tokens: int = 0


class RAGAgent:
    def __init__(
        self,
        cfg:          Config,
        llm:          LLMClient,
        embeddings:   _EmbeddingsHelper,
        vector_store: VectorStore,
    ):
        self.cfg           = cfg
        self.llm           = llm
        self.embeddings    = embeddings
        self.vs            = vector_store
        self._file_name:   str = ""
        self._chunks_n:    int = 0
        self._loader       = DocumentLoader()
        self._chunker      = Chunker(cfg.chat_agent)

    # ── Ingest ─────────────────────────────────────────────────────────────

    def ingest(self, file_bytes: bytes, file_name: str) -> int:
        tracer = trace.get_tracer("poc.rag_agent")

        with tracer.start_as_current_span("rag_agent.ingest") as span:
            span.set_attribute("file.name", file_name)

            # 1. Extract text
            text  = self._loader.load(file_bytes, file_name)
            span.set_attribute("ingest.text_chars", len(text))

            # 2. Chunk
            result = self._chunker.split(text, source=file_name)
            span.set_attribute("ingest.num_chunks", result.num_chunks)

            # 3. Clear previous index, embed + store in batches
            self.vs.clear()
            batch = self.cfg.embeddings.batch_size
            total_stored = 0

            for i in range(0, len(result.chunks), batch):
                chunk_batch = result.chunks[i : i + batch]
                vectors     = self.embeddings.embed_texts(chunk_batch)
                metadatas   = [{"source": file_name, "chunk_index": i + j} for j in range(len(chunk_batch))]
                self.vs.add_documents(chunk_batch, vectors, metadatas)
                total_stored += len(chunk_batch)

            self._file_name = file_name
            self._chunks_n  = result.num_chunks
            span.set_attribute("ingest.total_stored", total_stored)

            get_audit_writer().write_event(
                agent="rag_agent",
                event="ingest",
                file_name=file_name,
                extra={"chunks": result.num_chunks, "chars": len(text)},
            )
            log.info(f"Ingested '{file_name}': {result.num_chunks} chunks → vector store")
            return result.num_chunks

    # ── Query ──────────────────────────────────────────────────────────────

    def query(self, user_query: str, session_id: str = "") -> RAGAgentResponse:
        tracer  = trace.get_tracer("poc.rag_agent")
        t_total = time.perf_counter()

        with tracer.start_as_current_span("rag_agent.query") as span:
            span.set_attribute("session.id",     session_id)
            span.set_attribute("query.text",      user_query[:300])
            span.set_attribute("chunks.indexed",  self._chunks_n)

            top_k = self.cfg.chat_agent.top_k_results

            # Step 1 — embed query
            t_ret       = time.perf_counter()
            query_vec   = self.embeddings.embed_query(user_query)

            # Step 2 — vector search (nearest neighbours)
            hits        = self.vs.search(query_vec, top_k=top_k)
            ret_ms      = (time.perf_counter() - t_ret) * 1000

            span.set_attribute("retrieval.hits",    len(hits))
            span.set_attribute("retrieval.latency_ms", round(ret_ms, 2))
            span.set_attribute(
                "retrieval.scores",
                str([round(h.score, 4) for h in hits]),
            )

            get_audit_writer().write_event(
                session_id=session_id,
                agent="rag_agent",
                event="retrieval",
                file_name=self._file_name,
                user_query=user_query,
                retrieval_top_k=top_k,
                retrieval_scores=[round(h.score, 4) for h in hits],
                retrieval_latency_ms=round(ret_ms, 2),
            )

            # Step 3 — build context
            if hits:
                context = "\n\n---\n\n".join(
                    f"[Excerpt {i+1} | similarity={h.score:.3f}]\n{h.content}"
                    for i, h in enumerate(hits)
                )
            else:
                context = "No relevant excerpts found in the document."

            user_msg = f"Document excerpts:\n\n{context}\n\nQuestion: {user_query}"

            # Step 4 — LLM reasoning
            llm_resp = self.llm.complete(
                system_prompt=_SYSTEM_PROMPT,
                user_message=user_msg,
                session_id=session_id,
                span_name="rag_agent.llm_call",
            )

            total_ms = (time.perf_counter() - t_total) * 1000
            span.set_attribute("total_latency_ms", round(total_ms, 2))

            get_audit_writer().write_event(
                session_id=session_id,
                agent="rag_agent",
                event="response",
                file_name=self._file_name,
                user_query=user_query,
                llm_model=llm_resp.model,
                llm_prompt_tokens=llm_resp.prompt_tokens,
                llm_completion_tokens=llm_resp.completion_tokens,
                llm_latency_ms=round(llm_resp.latency_ms, 2),
                retrieval_latency_ms=round(ret_ms, 2),
                total_latency_ms=round(total_ms, 2),
                response_length=len(llm_resp.content),
            )

            return RAGAgentResponse(
                answer=llm_resp.content,
                sources=hits,
                chunks_indexed=self._chunks_n,
                total_latency_ms=round(total_ms, 2),
                retrieval_latency_ms=round(ret_ms, 2),
                llm_latency_ms=round(llm_resp.latency_ms, 2),
                prompt_tokens=llm_resp.prompt_tokens,
                completion_tokens=llm_resp.completion_tokens,
            )
