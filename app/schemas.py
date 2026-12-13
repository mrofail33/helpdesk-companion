from typing import Literal

from pydantic import BaseModel, Field


Outcome = Literal["answered", "low_score", "insufficient", "llm_error", "escalated", "step_cap"]


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    include_context: bool = False  # For the eval: return the text the model was given.


class Citation(BaseModel):
    n: int  # Matches the [n] marker in the answer text.
    url: str
    heading: str


class AskResponse(BaseModel):
    query_id: int
    answered: bool
    outcome: Outcome
    answer: str
    citations: list[Citation] = []
    handoff_url: str | None = None
    context: str | None = None


class AgentResponse(AskResponse):
    steps: int  # Model calls made, at most AGENT_MAX_STEPS.
    tools_called: list[str] = []
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    escalation_reason: str | None = None


class SearchHit(BaseModel):
    source_url: str
    heading: str
    body: str
    score: float


class FeedbackRequest(BaseModel):
    query_id: int
    vote: Literal[1, -1]
    note: str | None = Field(default=None, max_length=1000)
