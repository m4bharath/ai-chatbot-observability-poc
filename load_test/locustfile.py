"""
load_test/locustfile.py

Simulates concurrent users hitting both agents via the FastAPI sidecar.
Replaces the manual "everyone trigger a query at once" team test.

Run:
  locust -f load_test/locustfile.py --host http://localhost:8502
  Open: http://localhost:8089
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from locust import HttpUser, between, task

from utils.config_loader import load_config

cfg          = load_config()
TEST_QUERIES = cfg.load_test.test_queries or ["Summarize the document"]


class AgentUser(HttpUser):
    wait_time = between(1, 3)

    @task(3)
    def query_rag(self):
        query = random.choice(TEST_QUERIES)
        with self.client.post(
            "/api/rag",
            json={"query": query, "session_id": "load_test"},
            catch_response=True,
            timeout=60,
        ) as r:
            if r.status_code == 200:
                r.success()
            else:
                r.failure(f"HTTP {r.status_code}")

    @task(1)
    def query_data(self):
        query = random.choice(TEST_QUERIES)
        with self.client.post(
            "/api/data",
            json={"query": query, "session_id": "load_test"},
            catch_response=True,
            timeout=60,
        ) as r:
            if r.status_code == 200:
                r.success()
            else:
                r.failure(f"HTTP {r.status_code}")

    @task(1)
    def health_check(self):
        self.client.get("/health", name="health")
