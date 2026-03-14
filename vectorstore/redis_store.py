"""
vectorstore/redis_store.py

Vector store abstraction with two backends:
  - Redis   (RediSearch / redis-stack, HNSW index) — primary
  - ChromaDB (in-memory)                           — fallback

Every operation (add, search, clear) is a traced OTel span so you can
see the full pipeline in Phoenix:
  embed_query → vectorstore.search → (scores) → llm.complete
"""
from __future__ import annotations

import logging
import time
import uuid
from typing import Protocol, runtime_checkable

import numpy as np
from opentelemetry import trace
from pydantic import BaseModel

from utils.config_loader import EmbeddingsConfig, LLMConfig, VectorStoreConfig

log = logging.getLogger("poc.redis_store")


# ── Domain model ──────────────────────────────────────────────────────────────

class SearchResult(BaseModel):
    doc_id:   str
    content:  str
    score:    float
    metadata: dict = {}


# ── Embeddings helper (kept here to avoid circular imports) ───────────────────

class _EmbeddingsHelper:
    def __init__(self, emb_cfg: EmbeddingsConfig, llm_cfg: LLMConfig):
        self.cfg     = emb_cfg
        self.llm_cfg = llm_cfg
        self._client = None
        self._hf     = None

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        tracer = trace.get_tracer("poc.embeddings")
        with tracer.start_as_current_span("embeddings.embed_texts") as span:
            span.set_attribute("embeddings.provider", self.cfg.provider)
            span.set_attribute("embeddings.model",    self.cfg.model)
            span.set_attribute("embeddings.n_texts",  len(texts))
            t0 = time.perf_counter()

            if self.cfg.provider == "openai":
                if self._client is None:
                    from openai import OpenAI
                    self._client = OpenAI(
                        api_key=self.llm_cfg.api_key,
                        base_url=self.llm_cfg.endpoint_url,
                    )
                resp    = self._client.embeddings.create(model=self.cfg.model, input=texts)
                vectors = [item.embedding for item in resp.data]

            elif self.cfg.provider == "huggingface":
                from sentence_transformers import SentenceTransformer
                if self._hf is None:
                    self._hf = SentenceTransformer(self.cfg.model)
                vectors = self._hf.encode(texts, show_progress_bar=False).tolist()

            else:
                raise ValueError(f"Unknown embeddings provider: {self.cfg.provider}")

            latency_ms = (time.perf_counter() - t0) * 1000
            span.set_attribute("embeddings.latency_ms", round(latency_ms, 2))
            log.info(f"Embedded {len(texts)} texts | {latency_ms:.0f}ms")
            return vectors

    def embed_query(self, text: str) -> list[float]:
        tracer = trace.get_tracer("poc.embeddings")
        with tracer.start_as_current_span("embeddings.embed_query") as span:
            span.set_attribute("embeddings.provider", self.cfg.provider)
            span.set_attribute("embeddings.model",    self.cfg.model)
            t0 = time.perf_counter()
            vec = self.embed_texts([text])[0]
            span.set_attribute("embeddings.latency_ms", round((time.perf_counter() - t0) * 1000, 2))
            return vec


# ── Protocol ──────────────────────────────────────────────────────────────────

@runtime_checkable
class VectorStore(Protocol):
    def add_documents(
        self,
        texts:      list[str],
        embeddings: list[list[float]],
        metadatas:  list[dict],
    ) -> list[str]: ...

    def search(
        self,
        query_embedding: list[float],
        top_k: int,
    ) -> list[SearchResult]: ...

    def clear(self) -> None: ...


# ── Redis backend ─────────────────────────────────────────────────────────────

class RedisVectorStore:
    def __init__(self, cfg: VectorStoreConfig):
        self.cfg            = cfg.redis
        self._client        = None
        self._index_created = False

    def _client_(self):
        if self._client is None:
            import redis as _redis
            self._client = _redis.Redis(
                host=self.cfg.host,
                port=self.cfg.port,
                password=self.cfg.password,
                db=self.cfg.db,
                decode_responses=False,
            )
        return self._client

    def _ensure_index(self, dims: int) -> None:
        if self._index_created:
            return
        from redis.commands.search.field import TagField, TextField, VectorField
        from redis.commands.search.index_definition import IndexDefinition, IndexType

        client = self._client_()
        try:
            client.ft(self.cfg.index_name).info()
            self._index_created = True
            return
        except Exception:
            pass

        schema = (
            TextField("content"),
            TagField("doc_id"),
            VectorField(
                "embedding",
                "HNSW",
                {"TYPE": "FLOAT32", "DIM": dims, "DISTANCE_METRIC": "COSINE"},
            ),
        )
        client.ft(self.cfg.index_name).create_index(
            schema,
            definition=IndexDefinition(prefix=["doc:"], index_type=IndexType.HASH),
        )
        self._index_created = True
        log.info(f"Redis index '{self.cfg.index_name}' created (dims={dims})")

    def add_documents(self, texts, embeddings, metadatas) -> list[str]:
        tracer = trace.get_tracer("poc.redis_store")
        with tracer.start_as_current_span("vectorstore.add_documents") as span:
            span.set_attribute("vectorstore.provider",  "redis")
            span.set_attribute("vectorstore.num_docs",  len(texts))
            span.set_attribute("vectorstore.index",     self.cfg.index_name)

            self._ensure_index(len(embeddings[0]))
            client = self._client_()
            pipe   = client.pipeline(transaction=False)
            ids    = []

            for text, emb, meta in zip(texts, embeddings, metadatas):
                doc_id    = str(uuid.uuid4())
                emb_bytes = np.array(emb, dtype=np.float32).tobytes()
                mapping   = {
                    "content":   text.encode("utf-8"),
                    "doc_id":    doc_id.encode("utf-8"),
                    "embedding": emb_bytes,
                }
                for k, v in meta.items():
                    mapping[k] = str(v).encode("utf-8")
                pipe.hset(f"doc:{doc_id}", mapping=mapping)
                if self.cfg.ttl_seconds > 0:
                    pipe.expire(f"doc:{doc_id}", self.cfg.ttl_seconds)
                ids.append(doc_id)

            pipe.execute()
            span.set_attribute("vectorstore.stored", len(ids))
            return ids

    def search(self, query_embedding, top_k) -> list[SearchResult]:
        tracer = trace.get_tracer("poc.redis_store")
        with tracer.start_as_current_span("vectorstore.search") as span:
            span.set_attribute("vectorstore.provider", "redis")
            span.set_attribute("vectorstore.top_k",    top_k)
            span.set_attribute("vectorstore.index",    self.cfg.index_name)
            t0 = time.perf_counter()

            from redis.commands.search.query import Query
            client    = self._client_()
            emb_bytes = np.array(query_embedding, dtype=np.float32).tobytes()

            q = (
                Query(f"*=>[KNN {top_k} @embedding $vec AS score]")
                .sort_by("score")
                .return_fields("content", "doc_id", "score")
                .dialect(2)
            )
            try:
                results = client.ft(self.cfg.index_name).search(q, query_params={"vec": emb_bytes})
                hits = []
                for doc in results.docs:
                    content = doc.content if isinstance(doc.content, str) else doc.content.decode("utf-8")
                    hits.append(SearchResult(doc_id=doc.doc_id, content=content, score=float(doc.score)))
            except Exception as exc:
                log.error(f"Redis search error: {exc}")
                hits = []

            latency_ms = (time.perf_counter() - t0) * 1000
            span.set_attribute("vectorstore.results", len(hits))
            span.set_attribute("vectorstore.latency_ms", round(latency_ms, 2))
            if hits:
                span.set_attribute("vectorstore.top_score", round(hits[0].score, 4))
            return hits

    def clear(self) -> None:
        client = self._client_()
        try:
            client.ft(self.cfg.index_name).dropindex(delete_documents=True)
            self._index_created = False
            log.info(f"Redis index '{self.cfg.index_name}' cleared.")
        except Exception:
            pass


# ── ChromaDB backend ──────────────────────────────────────────────────────────

class ChromaVectorStore:
    def __init__(self, cfg: VectorStoreConfig):
        self.cfg         = cfg.chromadb
        self._collection = None

    def _col(self):
        if self._collection is None:
            import chromadb
            client = chromadb.Client()
            self._collection = client.get_or_create_collection(
                self.cfg.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        return self._collection

    def add_documents(self, texts, embeddings, metadatas) -> list[str]:
        tracer = trace.get_tracer("poc.redis_store")
        with tracer.start_as_current_span("vectorstore.add_documents") as span:
            span.set_attribute("vectorstore.provider", "chromadb")
            span.set_attribute("vectorstore.num_docs", len(texts))
            ids = [str(uuid.uuid4()) for _ in texts]
            self._col().add(ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas)
            return ids

    def search(self, query_embedding, top_k) -> list[SearchResult]:
        tracer = trace.get_tracer("poc.redis_store")
        with tracer.start_as_current_span("vectorstore.search") as span:
            span.set_attribute("vectorstore.provider", "chromadb")
            span.set_attribute("vectorstore.top_k",    top_k)
            t0 = time.perf_counter()
            res = self._col().query(query_embeddings=[query_embedding], n_results=top_k)
            hits = [
                SearchResult(doc_id=res["ids"][0][i], content=doc, score=1 - res["distances"][0][i])
                for i, doc in enumerate(res["documents"][0])
            ]
            span.set_attribute("vectorstore.latency_ms", round((time.perf_counter() - t0) * 1000, 2))
            return hits

    def clear(self) -> None:
        if self._collection:
            import chromadb
            chromadb.Client().delete_collection(self.cfg.collection_name)
            self._collection = None


# ── Factory ───────────────────────────────────────────────────────────────────

def build_vector_store(cfg: VectorStoreConfig) -> VectorStore:
    if cfg.provider == "redis":
        return RedisVectorStore(cfg)
    if cfg.provider == "chromadb":
        return ChromaVectorStore(cfg)
    raise ValueError(f"Unknown vector store provider: {cfg.provider}")
