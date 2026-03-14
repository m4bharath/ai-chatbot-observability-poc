"""
observability/dynatrace_logger.py

Emits structured log lines in a format that Dynatrace Log Monitoring
can parse automatically (JSON-per-line with standard DT fields).

Also provides a helper to push custom metrics via the DT Metrics API v2.
"""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from typing import Any, Optional

import requests

from utils.config_loader import Config

log = logging.getLogger("poc.dynatrace_logger")


class DynatraceLogger:
    """
    Structured JSON logger that emits lines compatible with
    Dynatrace Log Monitoring ingest (file-based or API push).

    When DT is not configured, it degrades gracefully to a regular logger.
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.dt = cfg.observability.dynatrace
        self._log_file = cfg.observability.log_file

    # ── Structured log line ───────────────────────────────────────────────

    def _emit(self, level: str, message: str, **extra: Any) -> None:
        record: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "severity": level.upper(),
            "service.name": self.dt.service_name,
            "service.version": self.dt.service_version,
            "environment": self.dt.environment,
            "message": message,
            **extra,
        }
        line = json.dumps(record)
        # Write to log file (DT OneAgent picks this up automatically)
        with open(self._log_file, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def info(self, message: str, **extra: Any) -> None:
        log.info(message)
        self._emit("INFO", message, **extra)

    def warning(self, message: str, **extra: Any) -> None:
        log.warning(message)
        self._emit("WARN", message, **extra)

    def error(self, message: str, **extra: Any) -> None:
        log.error(message)
        self._emit("ERROR", message, **extra)

    # ── DT Metrics API v2 (custom metrics) ───────────────────────────────

    def push_metric(
        self,
        metric_key: str,
        value: float,
        dimensions: Optional[dict[str, str]] = None,
    ) -> None:
        """
        Push a single custom metric to Dynatrace Metrics Ingest API.
        Metric key format: poc.<name>  e.g. poc.llm_latency_ms
        """
        if not self.dt.enabled:
            return

        endpoint = self.dt.otlp_endpoint
        token = self.dt.api_token
        if not endpoint or not token:
            return

        # Build MINT line protocol
        dim_str = ""
        if dimensions:
            dim_str = "," + ",".join(f'{k}="{v}"' for k, v in dimensions.items())

        mint_line = f"{metric_key}{dim_str} {value}"
        metrics_url = endpoint.replace("/api/v2/otlp", "/api/v2/metrics/ingest")

        try:
            resp = requests.post(
                metrics_url,
                headers={
                    "Authorization": f"Api-Token {token}",
                    "Content-Type": "text/plain; charset=utf-8",
                },
                data=mint_line,
                timeout=5,
            )
            if resp.status_code not in (200, 202):
                log.warning(f"DT metric push failed: {resp.status_code} {resp.text[:200]}")
        except Exception as exc:
            log.warning(f"DT metric push exception: {exc}")

    # ── LLM event shortcut ────────────────────────────────────────────────

    def log_llm_event(
        self,
        agent: str,
        session_id: str,
        query: str,
        latency_ms: float,
        prompt_tokens: int,
        completion_tokens: int,
        model: str,
        status: str = "ok",
    ) -> None:
        self.info(
            f"llm.response | agent={agent} status={status} latency={latency_ms:.0f}ms",
            agent=agent,
            session_id=session_id,
            query_preview=query[:100],
            latency_ms=round(latency_ms, 2),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            model=model,
            status=status,
        )
        # Push individual metrics for DT charting
        dims = {"agent": agent, "model": model, "status": status}
        self.push_metric("poc.llm_latency_ms", latency_ms, dims)
        self.push_metric("poc.llm_prompt_tokens", float(prompt_tokens), dims)
        self.push_metric("poc.llm_completion_tokens", float(completion_tokens), dims)


# ── Singleton ─────────────────────────────────────────────────────────────────

_dt_logger: Optional[DynatraceLogger] = None


def init_dt_logger(cfg: Config) -> DynatraceLogger:
    global _dt_logger
    _dt_logger = DynatraceLogger(cfg)
    return _dt_logger


def get_dt_logger() -> DynatraceLogger:
    if _dt_logger is None:
        raise RuntimeError("Call init_dt_logger(cfg) before get_dt_logger().")
    return _dt_logger
