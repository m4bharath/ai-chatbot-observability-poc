"""
observability/phoenix_tracer.py

Bootstraps the full observability stack:
  1. Structured logging  →  rotating file + stdout
  2. Arize Phoenix       →  in-process local OTLP collector
                            (LangSmith-style trace/span UI at localhost:6006)
  3. Dynatrace           →  remote OTLP HTTP export (when enabled in config)

Call setup_tracing(cfg) once at application startup.
All other modules obtain a tracer via get_tracer().
"""
from __future__ import annotations

import logging
import logging.handlers
import sys
from pathlib import Path
from typing import Optional

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, ConsoleSpanExporter

from utils.config_loader import Config

_tracer: Optional[trace.Tracer] = None
log = logging.getLogger("poc.tracer")


# ── Logging ───────────────────────────────────────────────────────────────────

def setup_logging(cfg: Config) -> None:
    log_path = Path(cfg.observability.log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)-30s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    level = getattr(logging, cfg.observability.log_level, logging.INFO)
    root = logging.getLogger()
    root.setLevel(level)

    fh = logging.handlers.RotatingFileHandler(
        log_path, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8"
    )
    fh.setFormatter(fmt)
    root.addHandler(fh)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    root.addHandler(sh)


# ── OTel + Phoenix + Dynatrace ────────────────────────────────────────────────

def setup_tracing(cfg: Config) -> trace.Tracer:
    global _tracer

    resource = Resource.create({
        "service.name":    cfg.observability.dynatrace.service_name,
        "service.version": cfg.observability.dynatrace.service_version,
        "deployment.environment": cfg.observability.dynatrace.environment,
    })

    provider = TracerProvider(resource=resource)

    # ── Arize Phoenix (local) ────────────────────────────────────
    if cfg.observability.phoenix.enabled:
        try:
            import phoenix as px
            px.launch_app()  # starts in-process, no Docker needed

            phoenix_endpoint = (
                f"http://{cfg.observability.phoenix.host}"
                f":{cfg.observability.phoenix.port}/v1/traces"
            )
            provider.add_span_processor(
                BatchSpanProcessor(OTLPSpanExporter(endpoint=phoenix_endpoint))
            )
            log.info(
                f"Arize Phoenix running → "
                f"http://{cfg.observability.phoenix.host}:{cfg.observability.phoenix.port}"
            )
        except Exception as exc:
            log.warning(f"Phoenix init skipped: {exc}")

    # ── Dynatrace (remote OTLP) ──────────────────────────────────
    if cfg.observability.dynatrace.enabled:
        endpoint = cfg.observability.dynatrace.otlp_endpoint
        token    = cfg.observability.dynatrace.api_token
        if endpoint and token:
            provider.add_span_processor(
                BatchSpanProcessor(
                    OTLPSpanExporter(
                        endpoint=f"{endpoint}/v1/traces",
                        headers={"Authorization": f"Api-Token {token}"},
                    )
                )
            )
            log.info("Dynatrace OTLP exporter registered.")
        else:
            log.warning("Dynatrace enabled in config but DT_OTLP_ENDPOINT / DT_API_TOKEN env vars are missing.")

    # Debug console exporter
    if cfg.app.debug:
        provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))

    trace.set_tracer_provider(provider)
    _tracer = trace.get_tracer(cfg.app.name, cfg.app.version)
    return _tracer


def get_tracer() -> trace.Tracer:
    global _tracer
    if _tracer is None:
        # Fallback: no-op tracer (safe for unit tests)
        _tracer = trace.get_tracer("poc.noop")
    return _tracer
