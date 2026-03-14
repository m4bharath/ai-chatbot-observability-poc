"""
llm/llm_client.py

Thin wrapper around OpenAI-compatible and Anthropic APIs.
Every call creates an OTel child span that appears in Phoenix
and Dynatrace as:  router.query → agent.query → llm.complete
"""
from __future__ import annotations

import logging
import time

from opentelemetry import trace
from pydantic import BaseModel

from utils.config_loader import LLMConfig

log = logging.getLogger("poc.llm_client")


class LLMResponse(BaseModel):
    content:           str
    model:             str   = ""
    prompt_tokens:     int   = 0
    completion_tokens: int   = 0
    latency_ms:        float = 0.0


class LLMClient:
    def __init__(self, cfg: LLMConfig):
        self.cfg     = cfg
        self._client = self._build()

    # ── Client factory ─────────────────────────────────────────────────────

    def _build(self):
        if self.cfg.provider in ("openai", "azure_openai"):
            from openai import OpenAI
            return OpenAI(
                api_key=self.cfg.api_key,
                base_url=self.cfg.endpoint_url,
                timeout=self.cfg.timeout_seconds,
            )
        if self.cfg.provider == "anthropic":
            import anthropic
            return anthropic.Anthropic(api_key=self.cfg.api_key)
        raise ValueError(f"Unknown LLM provider: {self.cfg.provider}")

    # ── Completion ─────────────────────────────────────────────────────────

    def complete(
        self,
        system_prompt: str,
        user_message:  str,
        session_id:    str = "",
        span_name:     str = "llm.complete",
    ) -> LLMResponse:
        tracer = trace.get_tracer("poc.llm_client")

        with tracer.start_as_current_span(span_name) as span:
            span.set_attribute("llm.provider",       self.cfg.provider)
            span.set_attribute("llm.model",          self.cfg.model)
            span.set_attribute("llm.temperature",    self.cfg.temperature)
            span.set_attribute("llm.max_tokens",     self.cfg.max_tokens)
            span.set_attribute("session.id",         session_id)
            span.set_attribute("input.system_len",   len(system_prompt))
            span.set_attribute("input.user_len",     len(user_message))

            t0 = time.perf_counter()

            try:
                if self.cfg.provider in ("openai", "azure_openai"):
                    resp = self._client.chat.completions.create(
                        model=self.cfg.model,
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user",   "content": user_message},
                        ],
                        max_tokens=self.cfg.max_tokens,
                        temperature=self.cfg.temperature,
                    )
                    content           = resp.choices[0].message.content or ""
                    prompt_tokens     = resp.usage.prompt_tokens     if resp.usage else 0
                    completion_tokens = resp.usage.completion_tokens if resp.usage else 0

                elif self.cfg.provider == "anthropic":
                    resp = self._client.messages.create(
                        model=self.cfg.model,
                        max_tokens=self.cfg.max_tokens,
                        system=system_prompt,
                        messages=[{"role": "user", "content": user_message}],
                    )
                    content           = resp.content[0].text if resp.content else ""
                    prompt_tokens     = resp.usage.input_tokens  if resp.usage else 0
                    completion_tokens = resp.usage.output_tokens if resp.usage else 0

                latency_ms = (time.perf_counter() - t0) * 1000

                span.set_attribute("llm.prompt_tokens",     prompt_tokens)
                span.set_attribute("llm.completion_tokens", completion_tokens)
                span.set_attribute("llm.latency_ms",        round(latency_ms, 2))
                span.set_attribute("output.len",            len(content))
                span.set_status(trace.StatusCode.OK)

                log.info(
                    f"LLM | model={self.cfg.model} "
                    f"prompt_tok={prompt_tokens} "
                    f"completion_tok={completion_tokens} "
                    f"latency={latency_ms:.0f}ms"
                )

                return LLMResponse(
                    content=content,
                    model=self.cfg.model,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    latency_ms=latency_ms,
                )

            except Exception as exc:
                span.record_exception(exc)
                span.set_status(trace.StatusCode.ERROR, str(exc))
                log.error(f"LLM error: {exc}")
                raise
