"""
ingestion/pdf_loader.py

Extracts plain text from PDF, TXT, and DOCX files.
Returns raw text string — chunking is handled separately by chunker.py.
"""
from __future__ import annotations

import io
import logging

from opentelemetry import trace

log = logging.getLogger("poc.pdf_loader")


class DocumentLoader:
    def load(self, file_bytes: bytes, file_name: str) -> str:
        tracer = trace.get_tracer("poc.pdf_loader")

        with tracer.start_as_current_span("pdf_loader.load") as span:
            ext = file_name.rsplit(".", 1)[-1].lower()
            span.set_attribute("file.name", file_name)
            span.set_attribute("file.extension", ext)

            if ext == "pdf":
                text = self._load_pdf(file_bytes)
            elif ext == "txt":
                text = file_bytes.decode("utf-8", errors="replace")
            elif ext in ("docx", "doc"):
                text = self._load_docx(file_bytes)
            else:
                raise ValueError(f"DocumentLoader: unsupported extension '{ext}'")

            span.set_attribute("text.length", len(text))
            log.info(f"Extracted {len(text):,} chars from '{file_name}'")
            return text

    # ── PDF ────────────────────────────────────────────────────────────────

    def _load_pdf(self, data: bytes) -> str:
        try:
            import pdfplumber
            with pdfplumber.open(io.BytesIO(data)) as pdf:
                pages = [page.extract_text() or "" for page in pdf.pages]
            return "\n\n".join(pages)
        except ImportError:
            pass

        # Fallback to pypdf
        import pypdf
        reader = pypdf.PdfReader(io.BytesIO(data))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)

    # ── DOCX ───────────────────────────────────────────────────────────────

    def _load_docx(self, data: bytes) -> str:
        from docx import Document
        doc = Document(io.BytesIO(data))
        return "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())
