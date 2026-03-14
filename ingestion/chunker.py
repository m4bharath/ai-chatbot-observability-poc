"""
ingestion/chunker.py

Splits raw document text into overlapping word-based chunks.
Also generates per-chunk embeddings and stores them in the vector store.
Entire ingestion pipeline is one traced span visible in Phoenix.
"""
from __future__ import annotations

import logging
import time

from opentelemetry import trace
from pydantic import BaseModel

from utils.config_loader import ChatAgentConfig

log = logging.getLogger("poc.chunker")


class ChunkResult(BaseModel):
    chunks:        list[str]
    num_chunks:    int
    chunk_size:    int
    chunk_overlap: int
    source_chars:  int


class Chunker:
    def __init__(self, cfg: ChatAgentConfig):
        self.size    = cfg.chunk_size
        self.overlap = cfg.chunk_overlap

    def split(self, text: str, source: str = "") -> ChunkResult:
        tracer = trace.get_tracer("poc.chunker")

        with tracer.start_as_current_span("chunker.split") as span:
            span.set_attribute("chunk.size",    self.size)
            span.set_attribute("chunk.overlap", self.overlap)
            span.set_attribute("source",        source)
            span.set_attribute("input.chars",   len(text))

            words  = text.split()
            chunks = []
            i      = 0

            while i < len(words):
                chunk = " ".join(words[i : i + self.size])
                if chunk.strip():
                    chunks.append(chunk)
                i += self.size - self.overlap

            span.set_attribute("output.num_chunks", len(chunks))
            log.info(f"Chunked '{source}': {len(words)} words → {len(chunks)} chunks")

            return ChunkResult(
                chunks=chunks,
                num_chunks=len(chunks),
                chunk_size=self.size,
                chunk_overlap=self.overlap,
                source_chars=len(text),
            )
