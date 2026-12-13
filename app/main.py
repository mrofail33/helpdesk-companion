import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Response
from fastapi.staticfiles import StaticFiles
from groq import GroqError, RateLimitError
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from psycopg.errors import ForeignKeyViolation

from app import agent, metrics
from app.db import pool
from app.embedding import embed
from app.generate import MOCK_LLM, MODEL, generate, render_articles, require_provider
from app.retrieve import SCORE_THRESHOLD, load_articles, search
from app.schemas import AgentResponse, AskRequest, AskResponse, FeedbackRequest, SearchHit

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("helpdesk")

HANDOFF_URL = os.environ.get("HANDOFF_URL", "https://render.com/contact")
NOT_COVERED = (
    "I couldn't find an answer to that in the help articles, so I won't guess. "
    "A person on the support team can help."
)
UNAVAILABLE = (
    "I can't write an answer right now. Try again in a minute, or ask a person on the support team."
)
WEB_DIST = Path(__file__).resolve().parent.parent / "web" / "dist"


@asynccontextmanager
async def lifespan(_: FastAPI):
    embed(["warm up"])  # Load the model now, not during the first question.
    pool.open()
    if MOCK_LLM:
        log.warning("MOCK_LLM=1: every answer is canned. For load tests only.")
    try:
        require_provider()
    except GroqError as error:
        log.critical("NO LLM PROVIDER. /ask will return 503 until this is fixed: %s", error)
    yield
    pool.close()


app = FastAPI(title="helpdesk-companion", lifespan=lifespan)


def save_query(question: str, answered: bool, top_score: float) -> int:
    with pool.connection() as conn:
        return conn.execute(
            "INSERT INTO queries (question, answered, top_score) VALUES (%s, %s, %s) RETURNING id",
            (question, answered, top_score),
        ).fetchone().id


@app.post("/ask")
def ask(request: AskRequest, response: Response) -> AskResponse:
    """Answer, or hand off. Returns 503 (with a handoff) when no LLM provider is usable."""
    with metrics.ASK_SECONDS.time():
        hits = search(request.question)
        top_score = hits[0].score if hits else 0.0
        metrics.TOP_SCORE.observe(top_score)

        result, context = None, None
        try:
            require_provider()
            if top_score < SCORE_THRESHOLD:
                outcome = "low_score"  # The model is never called.
            else:
                articles = load_articles(hits)
                context = render_articles(articles)
                result = generate(request.question, articles)
                outcome = "answered" if result else "insufficient"
        except GroqError as error:
            log.error("LLM unavailable: %s", error)
            outcome = "llm_error"
            if not isinstance(error, RateLimitError):  # Rate limits pass on their own.
                response.status_code = 503
        metrics.ASKS.labels(outcome).inc()
        metrics.QUERIES.inc()
        if result is None:
            metrics.FALLBACKS.inc()
        query_id = save_query(request.question, result is not None, top_score)

    if result is None:
        log.warning("handoff query_id=%s outcome=%s top_score=%.3f", query_id, outcome, top_score)
    answer, citations = result or (UNAVAILABLE if outcome == "llm_error" else NOT_COVERED, [])
    return AskResponse(
        query_id=query_id,
        answered=result is not None,
        outcome=outcome,
        answer=answer,
        citations=citations,
        handoff_url=None if result else HANDOFF_URL,
        context=context if request.include_context else None,
    )


@app.post("/ask/agent")
def ask_agent(request: AskRequest, response: Response) -> AgentResponse:
    """The tool-calling path (app/agent.py): the model searches and escalates on its own, within
    a step cap. Hands off on escalation, on the cap, and on an unsupported answer."""
    with metrics.ASK_SECONDS.time():
        try:
            require_provider()
            result = agent.run(request.question)
        except GroqError as error:
            log.error("LLM unavailable: %s", error)
            if not isinstance(error, RateLimitError):
                response.status_code = 503
            result = agent.AgentResult(outcome="llm_error")
        answered = result.outcome == "answered"
        metrics.ASKS.labels(result.outcome).inc()
        metrics.QUERIES.inc()
        metrics.AGENT_STEPS.observe(result.steps)
        if not answered:
            metrics.FALLBACKS.inc()
        query_id = save_query(request.question, answered, result.top_score)

    if not answered:
        log.warning("agent handoff query_id=%s outcome=%s steps=%s", query_id, result.outcome, result.steps)
    message = UNAVAILABLE if result.outcome == "llm_error" else NOT_COVERED
    return AgentResponse(
        query_id=query_id,
        answered=answered,
        outcome=result.outcome,
        answer=result.answer if answered else message,
        citations=result.citations,
        handoff_url=None if answered else HANDOFF_URL,
        steps=result.steps,
        tools_called=result.tools_called,
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
        seconds=round(result.seconds, 3),
        escalation_reason=result.escalation_reason,
    )


@app.post("/search")
def search_chunks(request: AskRequest) -> list[SearchHit]:
    """Retrieval only, no LLM. The eval uses this to score retrieval for free."""
    return [SearchHit(**row._asdict()) for row in search(request.question)]


@app.post("/feedback", status_code=204)
def feedback(request: FeedbackRequest) -> None:
    try:
        with pool.connection() as conn:
            conn.execute(
                "INSERT INTO feedback (query_id, vote, note) VALUES (%s, %s, %s)",
                (request.query_id, request.vote, request.note),
            )
    except ForeignKeyViolation:
        raise HTTPException(404, "Unknown query_id")
    metrics.FEEDBACK.labels("up" if request.vote == 1 else "down").inc()
    if request.vote == -1:
        metrics.THUMBS_DOWN.inc()


@app.get("/metrics")
def prometheus_metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/healthz")
def healthz() -> dict:
    # No database query: health checks would otherwise keep Neon awake all month.
    return {"status": "ok", "model": MODEL, "threshold": SCORE_THRESHOLD}


if WEB_DIST.exists():
    app.mount("/", StaticFiles(directory=WEB_DIST, html=True))
