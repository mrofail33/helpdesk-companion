from typing import get_args

from prometheus_client import Counter, Histogram

from app.schemas import Outcome

ASKS = Counter("helpdesk_asks_total", "Questions asked, by outcome", ["outcome"])
ASK_SECONDS = Histogram(
    "helpdesk_ask_seconds",
    "Time to handle /ask",
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 15, 30, 60),
)
TOP_SCORE = Histogram(
    "helpdesk_top_score",
    "Best cosine similarity per question",
    buckets=[i / 20 for i in range(1, 20)],
)
AGENT_STEPS = Histogram(
    "helpdesk_agent_steps", "Model calls per /ask/agent request", buckets=(1, 2, 3, 4, 5, 6, 8)
)
FEEDBACK = Counter("helpdesk_feedback_total", "Feedback votes", ["vote"])

QUERIES = Counter("queries_total", "Questions asked")
FALLBACKS = Counter("fallback_total", "Questions handed to a person")
THUMBS_DOWN = Counter("thumbs_down_total", "Negative feedback votes")
TOKENS = Counter("tokens_total", "LLM tokens consumed (estimated when MOCK_LLM=1)")
RETRIEVAL_LATENCY = Histogram(
    "retrieval_latency_seconds",
    "Time to embed the question and search the articles",
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 1.5, 2, 3, 5, 10),
)

# Create every series at 0 so rate() and alerts work before the first event.
for outcome in get_args(Outcome):
    ASKS.labels(outcome)
for vote in ("up", "down"):
    FEEDBACK.labels(vote)
