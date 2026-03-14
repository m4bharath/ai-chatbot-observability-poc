# AI Chatbot Observability PoC

## Overview

This project introduces **observability into an existing Retrieval
Augmented Generation (RAG) document chatbot**.

The PoC provides visibility into:

-   Retrieval latency
-   LLM response time
-   Token usage
-   System performance under concurrent load

Technologies used:

-   **Arize Phoenix** -- AI observability
-   **Locust** -- Load testing
-   **Dynatrace** -- Enterprise monitoring
-   **Redis** -- Vector database
-   **Groq** -- LLM inference

------------------------------------------------------------------------

## Architecture

``` mermaid
flowchart TD

Users --> Streamlit
Streamlit --> FastAPI

FastAPI --> Router

Router --> DataAgent
Router --> RAGAgent

DataAgent --> Pandas

RAGAgent --> Redis
Redis --> LLM

LLM --> Response

Phoenix -. Observability .-> FastAPI
Locust -. Load Testing .-> FastAPI
Dynatrace -. Monitoring .-> FastAPI
```

------------------------------------------------------------------------

## Components

### Data Agent

Handles structured data queries.

-   Accepts CSV / XLSX
-   Converts data to pandas DataFrame
-   Answers analytical queries

------------------------------------------------------------------------

### RAG Agent

Handles document based Q&A.

Supported formats:

-   PDF
-   TXT
-   DOCX

Pipeline:

Document → Chunking → Embedding → Redis Storage

User Query → Embedding → Vector Search → Context Retrieval → LLM
Response

------------------------------------------------------------------------

## Observability

### Phoenix

Provides:

-   Prompt tracing
-   Token usage monitoring
-   Latency tracking
-   Session tracing

Dashboard:

http://localhost:6006

------------------------------------------------------------------------

### Locust

Simulates concurrent users interacting with the chatbot.

Endpoints tested:

/api/rag\
/api/data\
/health

Locust dashboard:

http://localhost:8089

------------------------------------------------------------------------

## Example Load Test Results

  Metric        Value
  ------------- -------
  Requests      162
  Failures      30
  Avg latency   \~15s
  P95 latency   \~60s

Primary bottleneck observed: **LLM inference latency**.

------------------------------------------------------------------------

## Dynatrace Integration

Enterprise Dynatrace will monitor:

-   LLM latency metrics
-   RAG retrieval latency
-   Query throughput
-   Failure rates
-   Infrastructure performance

------------------------------------------------------------------------

## Author

Bharath Munuswamy
