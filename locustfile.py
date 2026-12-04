"""Load test of /ask with the LLM mocked. Start the API with MOCK_LLM=1 first.

    locust --headless -u 50 -r 10 -t 2m --host http://127.0.0.1:8000

Half the questions come from a short list that repeats, half from about 3,000 others.
Set OFF_TOPIC=0.5 to force the HighFallbackRate alert.
"""

import json
import os
import random
from pathlib import Path

import requests
from locust import HttpUser, between, events, task

ROOT = Path(__file__).parent
OFF_TOPIC = float(os.environ.get("OFF_TOPIC", 0.05))


def read(path: str) -> list[dict]:
    return [json.loads(line) for line in (ROOT / path).read_text(encoding="utf-8").splitlines()]


COMMON = [row["question"] for row in read("eval/gold.jsonl") if row["expected_source_url"]]
RARE = [q for row in read("ingest/questions.jsonl") for q in row["questions"] if 3 <= len(q) <= 500]


@events.test_start.add_listener
def require_mock(environment, **_):
    """Stop rather than spend the daily Groq quota."""
    if requests.get(f"{environment.host}/healthz", timeout=10).json()["model"] != "mock":
        print("The API is using a real LLM. Restart it with MOCK_LLM=1.", flush=True)
        os._exit(2)


class Visitor(HttpUser):
    wait_time = between(1, 3)

    @task
    def ask(self):
        if random.random() < OFF_TOPIC:
            question = "Who won the 2018 World Cup?"  # Scores below the threshold.
        else:
            question = random.choice(random.choice((COMMON, RARE)))
        reply = self.client.post("/ask", json={"question": question})
        if reply.ok and random.random() < 0.2:
            vote = random.choice((1, 1, 1, -1))
            self.client.post("/feedback", json={"query_id": reply.json()["query_id"], "vote": vote})
