"""
utils/config_loader.py

Loads config/config.yaml into strongly-typed Pydantic v2 models.
All secrets are read from environment variables — never stored in config.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, Field, model_validator

from dotenv import load_dotenv
load_dotenv()

# ── Sub-models ────────────────────────────────────────────────────────────────

class AppConfig(BaseModel):
    name: str = "Chatbot Observability PoC"
    version: str = "1.0.0"
    debug: bool = False


class LLMConfig(BaseModel):
    provider: Literal["openai", "anthropic", "azure_openai"] = "openai"
    endpoint_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4o"
    api_key_env: str = "OPENAI_API_KEY"
    max_tokens: int = 1024
    temperature: float = 0.2
    timeout_seconds: int = 60

    @property
    def api_key(self) -> str:
        key = os.getenv(self.api_key_env, "")
        if not key:
            raise EnvironmentError(
                f"LLM API key env var '{self.api_key_env}' is not set."
            )
        return key


class EmbeddingsConfig(BaseModel):
    provider: Literal["openai", "huggingface"] = "openai"
    model: str = "text-embedding-3-small"
    dimensions: int = 1536
    batch_size: int = 100


class RedisConfig(BaseModel):
    host: str = "localhost"
    port: int = 6379
    password_env: str = ""
    db: int = 0
    index_name: str = "rag_index"
    ttl_seconds: int = 86400

    @property
    def password(self) -> Optional[str]:
        if not self.password_env:
            return None
        return os.getenv(self.password_env) or None

    @property
    def url(self) -> str:
        pwd = self.password
        if pwd:
            return f"redis://:{pwd}@{self.host}:{self.port}/{self.db}"
        return f"redis://{self.host}:{self.port}/{self.db}"


class ChromaDBConfig(BaseModel):
    persist_directory: str = "./chroma_data"
    collection_name: str = "rag_collection"


class VectorStoreConfig(BaseModel):
    provider: Literal["redis", "chromadb"] = "redis"
    redis: RedisConfig = Field(default_factory=RedisConfig)
    chromadb: ChromaDBConfig = Field(default_factory=ChromaDBConfig)


class DataAgentConfig(BaseModel):
    max_rows_in_prompt: int = 50
    sample_rows_on_large: bool = True


class ChatAgentConfig(BaseModel):
    chunk_size: int = 500
    chunk_overlap: int = 50
    top_k_results: int = 5


class RouterConfig(BaseModel):
    data_extensions: list[str] = Field(default_factory=lambda: ["csv", "xlsx", "xls"])
    chat_extensions: list[str] = Field(default_factory=lambda: ["pdf", "txt", "docx", "doc"])


class AuditConfig(BaseModel):
    enabled: bool = True
    file_path: str = "./audit/audit_log.jsonl"


class PhoenixConfig(BaseModel):
    enabled: bool = True
    host: str = "localhost"
    port: int = 6006
    project_name: str = "chatbot-observability-poc"


class DynatraceConfig(BaseModel):
    enabled: bool = False
    otlp_endpoint_env: str = "DT_OTLP_ENDPOINT"
    api_token_env: str = "DT_API_TOKEN"
    service_name: str = "chatbot-observability-poc"
    service_version: str = "1.0.0"
    environment: str = "poc"

    @property
    def otlp_endpoint(self) -> str:
        return os.getenv(self.otlp_endpoint_env, "")

    @property
    def api_token(self) -> str:
        return os.getenv(self.api_token_env, "")


class ObservabilityConfig(BaseModel):
    phoenix: PhoenixConfig = Field(default_factory=PhoenixConfig)
    dynatrace: DynatraceConfig = Field(default_factory=DynatraceConfig)
    log_level: str = "INFO"
    log_file: str = "./logs/app.log"


class LoadTestConfig(BaseModel):
    sidecar_host: str = "http://localhost:8502"
    locust_ui_port: int = 8089
    num_users: int = 20
    spawn_rate: int = 5
    run_time: str = "60s"
    test_queries: list[str] = Field(default_factory=list)


# ── Root ──────────────────────────────────────────────────────────────────────

class Config(BaseModel):
    app: AppConfig = Field(default_factory=AppConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    embeddings: EmbeddingsConfig = Field(default_factory=EmbeddingsConfig)
    vector_store: VectorStoreConfig = Field(default_factory=VectorStoreConfig)
    data_agent: DataAgentConfig = Field(default_factory=DataAgentConfig)
    chat_agent: ChatAgentConfig = Field(default_factory=ChatAgentConfig)
    router: RouterConfig = Field(default_factory=RouterConfig)
    audit: AuditConfig = Field(default_factory=AuditConfig)
    observability: ObservabilityConfig = Field(default_factory=ObservabilityConfig)
    load_test: LoadTestConfig = Field(default_factory=LoadTestConfig)

    @model_validator(mode="after")
    def _ensure_dirs(self) -> "Config":
        Path(self.audit.file_path).parent.mkdir(parents=True, exist_ok=True)
        Path(self.observability.log_file).parent.mkdir(parents=True, exist_ok=True)
        return self


# ── Loader (cached — safe to call anywhere) ───────────────────────────────────

_CONFIG_PATH = Path(__file__).parent.parent / "config" / "config.yaml"


@lru_cache(maxsize=1)
def load_config(path: str | None = None) -> Config:
    p = Path(path) if path else _CONFIG_PATH
    with open(p, "r") as f:
        raw = yaml.safe_load(f)
    return Config.model_validate(raw)
