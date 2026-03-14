"""
ui/streamlit_app.py

Streamlit frontend — single-page app with 3 tabs:
  1. Chat          — upload file, ask questions (routes to correct agent automatically)
  2. Audit Log     — live JSONL audit records with charts
  3. Observability — links to Phoenix + Dynatrace + load test controls

Run: streamlit run ui/streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

# Make project root importable when running from ui/
sys.path.insert(0, str(Path(__file__).parent.parent))

import uuid

import pandas as pd
import streamlit as st

# ── Bootstrap (once per process) ─────────────────────────────────────────────
from audit.audit_writer import get_audit_writer, init_audit_writer
from observability.dynatrace_logger import init_dt_logger
from observability.phoenix_tracer import setup_logging, setup_tracing
from utils.config_loader import load_config
from observability.dynatrace_tracing import init_dynatrace_tracing

init_dynatrace_tracing()


_CONFIG_PATH = str(Path(__file__).parent.parent / "config" / "config.yaml")


@st.cache_resource
def _bootstrap():
    cfg = load_config(_CONFIG_PATH)
    setup_logging(cfg)
    setup_tracing(cfg)
    init_audit_writer(cfg.audit.file_path, cfg.audit.enabled)
    init_dt_logger(cfg)

    from llm.llm_client import LLMClient
    from vectorstore.redis_store import _EmbeddingsHelper, build_vector_store
    from agents.data_agent import DataAgent
    from agents.rag_agent import RAGAgent
    from agents.router import RouterAgent

    llm        = LLMClient(cfg.llm)
    embeddings = _EmbeddingsHelper(cfg.embeddings, cfg.llm)
    vs         = build_vector_store(cfg.vector_store)
    data_agent = DataAgent(cfg, llm)
    rag_agent  = RAGAgent(cfg, llm, embeddings, vs)
    router     = RouterAgent(cfg.router, data_agent, rag_agent)

    return cfg, router, vs


cfg, router, vs = _bootstrap()

# ── Session state ─────────────────────────────────────────────────────────────
if "session_id"     not in st.session_state: st.session_state.session_id     = str(uuid.uuid4())
if "messages"       not in st.session_state: st.session_state.messages       = []
if "routed_to"      not in st.session_state: st.session_state.routed_to      = None
if "active_file"    not in st.session_state: st.session_state.active_file    = None
if "last_file_name" not in st.session_state: st.session_state.last_file_name = None

# ── Page ──────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title=cfg.app.name,
    page_icon="🔭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🔭 " + cfg.app.name)
    st.caption(f"v{cfg.app.version}")
    st.caption(f"Session: `{st.session_state.session_id[:8]}…`")
    st.divider()

    # Active agent badge
    if st.session_state.routed_to == "data_agent":
        st.success("📊 Data Agent active")
    elif st.session_state.routed_to == "rag_agent":
        st.info("💬 RAG Agent active")
    else:
        st.warning("⏳ No file loaded yet")

    if st.session_state.active_file:
        st.caption(f"📁 `{st.session_state.active_file}`")

    st.divider()
    st.subheader("Config")
    st.code(
        f"LLM      : {cfg.llm.model}\n"
        f"Embeddings: {cfg.embeddings.model}\n"
        f"VectorDB : {cfg.vector_store.provider}\n"
        f"Top-k    : {cfg.chat_agent.top_k_results}",
        language="text",
    )

    st.divider()
    st.subheader("Observability")
    ph = cfg.observability.phoenix
    st.markdown(f"[🔭 Phoenix traces](http://{ph.host}:{ph.port})")
    if cfg.observability.dynatrace.enabled:
        st.success("Dynatrace: connected")
    else:
        st.warning("Dynatrace: disabled")

    st.divider()
    if st.button("🗑 Clear session"):
        st.session_state.messages       = []
        st.session_state.routed_to      = None
        st.session_state.active_file    = None
        st.session_state.last_file_name = None
        st.session_state.session_id     = str(uuid.uuid4())
        vs.clear()
        st.rerun()


# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_chat, tab_audit, tab_obs = st.tabs(["💬 Chat", "📋 Audit Log", "🔭 Observability"])


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Chat (Router → Data Agent or RAG Agent)
# ═══════════════════════════════════════════════════════════════════════════════
with tab_chat:
    st.header("Chat with your data")

    # ── File upload ────────────────────────────────────────────────────────
    all_exts = cfg.router.data_extensions + cfg.router.chat_extensions
    uploaded = st.file_uploader(
        f"Upload a file ({', '.join('.' + e for e in all_exts)})",
        type=all_exts,
        key="file_uploader",
    )

    if uploaded and uploaded.name != st.session_state.last_file_name:
        with st.spinner(f"Routing and ingesting **{uploaded.name}**…"):
            try:
                decision = router.ingest_file(
                    uploaded.getvalue(),
                    uploaded.name,
                    session_id=st.session_state.session_id,
                )
                st.session_state.routed_to      = decision.agent_type
                st.session_state.active_file    = decision.file_name
                st.session_state.last_file_name = uploaded.name
                st.session_state.messages       = []

                agent_label = "📊 Data Agent" if decision.agent_type == "data_agent" else "💬 RAG Agent"
                st.success(f"✅ **{uploaded.name}** → {agent_label}  |  {decision.reason}")
            except Exception as exc:
                st.error(f"Ingestion error: {exc}")

    # ── Chat ───────────────────────────────────────────────────────────────
    if st.session_state.routed_to:
        # Render history
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("sources"):
                    with st.expander("📎 Retrieved excerpts", expanded=False):
                        for i, s in enumerate(msg["sources"], 1):
                            st.markdown(f"**Excerpt {i}** — similarity `{s['score']:.3f}`")
                            st.text(s["content"][:400] + ("…" if len(s["content"]) > 400 else ""))
                if msg.get("meta"):
                    st.caption(msg["meta"])

        user_input = st.chat_input("Ask a question about your file…")
        if user_input:
            st.session_state.messages.append({"role": "user", "content": user_input})
            with st.chat_message("user"):
                st.markdown(user_input)

            with st.chat_message("assistant"):
                with st.spinner("Thinking…"):
                    try:
                        resp = router.query(user_input, session_id=st.session_state.session_id)

                        st.markdown(resp.answer)

                        # Sources (RAG only)
                        sources_data = []
                        if hasattr(resp, "sources") and resp.sources:
                            sources_data = [{"score": s.score, "content": s.content} for s in resp.sources]
                            with st.expander("📎 Retrieved excerpts", expanded=False):
                                for i, s in enumerate(sources_data, 1):
                                    st.markdown(f"**Excerpt {i}** — similarity `{s['score']:.3f}`")
                                    st.text(s["content"][:400] + "…")

                        # Metrics caption
                        parts = [f"⏱ {resp.total_latency_ms:.0f}ms total"]
                        if hasattr(resp, "retrieval_latency_ms"):
                            parts.append(f"🔎 retrieval {resp.retrieval_latency_ms:.0f}ms")
                        parts.append(f"🤖 LLM {resp.llm_latency_ms:.0f}ms")
                        parts.append(f"🔢 {resp.prompt_tokens}↑ {resp.completion_tokens}↓ tokens")
                        meta = " | ".join(parts)
                        st.caption(meta)

                        st.session_state.messages.append({
                            "role":    "assistant",
                            "content": resp.answer,
                            "sources": sources_data,
                            "meta":    meta,
                        })

                    except Exception as exc:
                        st.error(f"Query error: {exc}")
    else:
        st.info("👆 Upload a file to get started.")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Audit Log
# ═══════════════════════════════════════════════════════════════════════════════
with tab_audit:
    st.header("Audit Log")
    st.caption(
        f"Live JSONL file: `{cfg.audit.file_path}`  "
        "— also ingested by Dynatrace Log Monitoring for dashboards"
    )

    col_refresh, col_clear = st.columns([1, 1])
    with col_refresh:
        if st.button("🔄 Refresh"):
            st.rerun()
    with col_clear:
        if st.button("🗑 Clear audit log"):
            get_audit_writer().clear()
            st.rerun()

    records = get_audit_writer().read_all()
    if not records:
        st.info("No audit records yet — run some queries.")
    else:
        df_a = pd.DataFrame(records)

        # KPI row
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Total events",  len(df_a))
        c2.metric("Avg latency",
                  f"{df_a['total_latency_ms'].dropna().mean():.0f}ms"
                  if "total_latency_ms" in df_a else "—")
        c3.metric("Total tokens",
                  f"{int((df_a.get('llm_prompt_tokens', pd.Series(0)).fillna(0) + df_a.get('llm_completion_tokens', pd.Series(0)).fillna(0)).sum()):,}")
        c4.metric("Data agent calls",
                  int((df_a["agent"] == "data_agent").sum()) if "agent" in df_a else 0)
        c5.metric("RAG agent calls",
                  int((df_a["agent"] == "rag_agent").sum()) if "agent" in df_a else 0)

        st.divider()

        if "agent" in df_a and "event" in df_a:
            ca, cb = st.columns(2)
            with ca:
                st.subheader("Events by agent")
                st.bar_chart(df_a["agent"].value_counts())
            with cb:
                st.subheader("Events by type")
                st.bar_chart(df_a["event"].value_counts())

        if "total_latency_ms" in df_a:
            st.subheader("End-to-end latency over time")
            lat = df_a[["timestamp", "total_latency_ms"]].dropna()
            if not lat.empty:
                lat["timestamp"] = pd.to_datetime(lat["timestamp"])
                st.line_chart(lat.sort_values("timestamp").set_index("timestamp")["total_latency_ms"])

        st.subheader("Raw records")
        st.dataframe(df_a, use_container_width=True, height=400)
        st.download_button(
            "⬇️ Download as CSV",
            data=df_a.to_csv(index=False).encode(),
            file_name="audit_log.csv",
            mime="text/csv",
        )


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Observability
# ═══════════════════════════════════════════════════════════════════════════════
with tab_obs:
    st.header("Observability")

    col_ph, col_dt = st.columns(2)

    # ── Phoenix ────────────────────────────────────────────────────────────
    with col_ph:
        st.subheader("🔭 Arize Phoenix (local)")
        ph = cfg.observability.phoenix
        phoenix_url = f"http://{ph.host}:{ph.port}"
        st.markdown(f"**URL:** [{phoenix_url}]({phoenix_url})")
        st.markdown("""
**What you'll see:**
- Every query as a root trace
- Child spans: `router.route` → `rag_agent.ingest` / `data_agent.query`
- Sub-spans: `embeddings.embed_query` → `vectorstore.search` → `llm.complete`
- Full prompt + response text on each span
- Token counts, latency histograms, similarity scores
- LangSmith-style waterfall view
""")
        if ph.enabled:
            st.success("Phoenix: enabled in config")
        else:
            st.warning("Phoenix: disabled — set `observability.phoenix.enabled: true`")

    # ── Dynatrace ──────────────────────────────────────────────────────────
    with col_dt:
        st.subheader("☁️ Dynatrace")
        dt = cfg.observability.dynatrace
        st.markdown("""
**Setup checklist:**
1. Create DT environment (SaaS trial or existing)
2. Generate API token with scopes: `openTelemetryTrace.ingest`, `logs.ingest`, `metrics.ingest`
3. Set env vars:
```
DT_OTLP_ENDPOINT=https://XXXXX.live.dynatrace.com/api/v2/otlp
DT_API_TOKEN=dt0c01.XXXXX
```
4. Flip `observability.dynatrace.enabled: true` in config.yaml
5. Restart app

**DT Dashboard tiles to create:**
- Distributed Traces → filter `service.name = chatbot-observability-poc`
- Log Viewer → parse `audit_log.jsonl`
- Custom metric charts: `poc.llm_latency_ms`, `poc.llm_prompt_tokens`
- Service flow (embed → redis → LLM waterfall)
""")
        if dt.enabled:
            st.success(f"Dynatrace: enabled → `{dt.service_name}`")
        else:
            st.warning("Dynatrace: disabled in config")

    st.divider()

    # ── Load testing ───────────────────────────────────────────────────────
    st.subheader("🏋️ Load Testing (replaces manual team testing)")
    lt = cfg.load_test
    st.markdown(f"""
**Why:** Instead of your team triggering queries manually to test LLM capacity,
run Locust with `{lt.num_users}` concurrent users at spawn rate `{lt.spawn_rate}/s`
for `{lt.run_time}`. All results flow into Phoenix + Dynatrace automatically.

**Start the sidecar (Terminal 1):**
```bash
uvicorn load_test.api_sidecar:app --port 8502
```

**Run Locust (Terminal 2):**
```bash
# Web UI — open http://localhost:{lt.locust_ui_port}
locust -f load_test/locustfile.py --host {lt.sidecar_host}

# Headless
locust -f load_test/locustfile.py \\
  --host {lt.sidecar_host} \\
  --headless --users {lt.num_users} \\
  --spawn-rate {lt.spawn_rate} \\
  --run-time {lt.run_time}
```

**In Dynatrace after the test:**
- Distributed Traces → see {lt.num_users} concurrent spans
- Custom metric `poc.llm_latency_ms` → p50/p95/p99 under load
- Pinpoint bottleneck: embedding? Redis lookup? LLM tokens/sec?
""")
