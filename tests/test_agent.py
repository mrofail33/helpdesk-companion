"""The tool-calling loop, driven by a scripted fake model. No network, database or model download."""

import json
from types import SimpleNamespace

import pytest
from fastapi import Response

from app import agent, main
from app.retrieve import Article
from app.schemas import AskRequest

DISKS = Article("https://x/docs/disks", "Disks", "Attach a persistent disk from the service settings.")
SSH = Article("https://x/docs/ssh", "SSH", "Add your public key to your account settings.")


def hit(url, score=0.8):
    return SimpleNamespace(source_url=url, score=score)


def fake_search(results):
    """search_fn returning the given hit lists in turn, and recording each query."""
    queries = []

    def search(query):
        queries.append(query)
        return results[min(len(queries), len(results)) - 1]

    search.queries = queries
    return search


def load(hits):
    by_url = {a.url: a for a in (DISKS, SSH)}
    return [by_url[h.source_url] for h in hits]


def tool_call(name, args, call_id="c1"):
    return SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=json.dumps(args)))


def reply(content=None, calls=None, prompt=100, completion=20):
    message = SimpleNamespace(content=content, tool_calls=calls)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message)],
        usage=SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion),
    )


@pytest.fixture
def script(monkeypatch):
    """Replace the model with a list of replies, returned one per call. Records what it was sent."""
    sent = []

    def install(*replies):
        queue = list(replies)

        def complete(messages):
            sent.append([dict(m) for m in messages])
            return queue.pop(0) if len(queue) > 1 else queue[0]

        monkeypatch.setattr(agent, "complete", complete)
        return sent

    return install


def test_searches_then_answers_with_citations(script):
    sent = script(
        reply(calls=[tool_call("search_articles", {"query": "add a disk"})]),
        reply(content="Open the service settings and attach a disk [1]."),
    )
    search = fake_search([[hit(DISKS.url)]])
    result = agent.run("How do I add a disk?", search, load)

    assert result.outcome == "answered"
    assert result.answer.endswith("[1].")
    assert [c.url for c in result.citations] == [DISKS.url]
    assert (result.steps, result.tools_called) == (2, ["search_articles"])
    assert (result.prompt_tokens, result.completion_tokens) == (200, 40)
    assert search.queries == ["add a disk"]
    # The second call saw the tool result, tied to the call that asked for it.
    tool_turn = sent[1][-1]
    assert tool_turn["role"] == "tool" and tool_turn["tool_call_id"] == "c1"
    assert 'number="1"' in tool_turn["content"]


def test_numbers_stay_stable_across_searches(script):
    script(
        reply(calls=[tool_call("search_articles", {"query": "disk"}, "c1")]),
        reply(calls=[tool_call("search_articles", {"query": "ssh"}, "c2")]),
        reply(content="Attach a disk [1] and add your key [2]."),
    )
    search = fake_search([[hit(DISKS.url)], [hit(SSH.url), hit(DISKS.url)]])
    result = agent.run("Disk and SSH?", search, load)

    assert result.outcome == "answered"
    assert [c.url for c in result.citations] == [DISKS.url, SSH.url]
    assert result.steps == 3


def test_escalate_tool_hands_off(script):
    script(reply(calls=[tool_call("escalate_to_human", {"reason": "refund request"})]))
    result = agent.run("I want a refund", fake_search([[]]), load)

    assert (result.outcome, result.answer, result.escalation_reason) == ("escalated", None, "refund request")
    assert result.steps == 1


def test_step_cap_hands_off(script, monkeypatch):
    monkeypatch.setattr(agent, "MAX_STEPS", 3)
    script(reply(calls=[tool_call("search_articles", {"query": "again"})]))  # Searches forever.
    search = fake_search([[hit(DISKS.url)]])
    result = agent.run("Loop?", search, load)

    assert result.outcome == "step_cap"
    assert result.steps == 3
    assert len(search.queries) == 3  # One search per allowed step, then it stops.


def test_low_scores_are_not_shown_to_the_model(script):
    sent = script(
        reply(calls=[tool_call("search_articles", {"query": "weather"})]),
        reply(content="INSUFFICIENT"),
    )
    result = agent.run("What's the weather?", fake_search([[hit(DISKS.url, score=0.1)]]), load)

    assert result.outcome == "insufficient"
    assert "No article matches" in sent[1][-1]["content"]
    assert result.top_score == pytest.approx(0.1)


@pytest.mark.parametrize("text", ["An answer that cites nothing.", "Cites an article it never saw [3].", ""])
def test_unsupported_answers_are_refused(script, text):
    script(
        reply(calls=[tool_call("search_articles", {"query": "disk"})]),
        reply(content=text),
    )
    assert agent.run("Disk?", fake_search([[hit(DISKS.url)]]), load).outcome == "insufficient"


def test_unknown_tool_and_bad_arguments_are_rejected_not_run(script):
    bad_json = SimpleNamespace(id="c2", function=SimpleNamespace(name="search_articles", arguments="{not json"))
    sent = script(
        reply(calls=[tool_call("delete_account", {"id": 1}, "c1"), bad_json]),
        reply(content="INSUFFICIENT"),
    )
    search = fake_search([[hit(DISKS.url)]])
    agent.run("Delete me", search, load)

    tool_turns = [m for m in sent[1] if m["role"] == "tool"]
    assert [t["tool_call_id"] for t in tool_turns] == ["c1", "c2"]
    assert all(t["content"].startswith("Tool call rejected") for t in tool_turns)
    assert search.queries == []


def test_mock_llm_runs_the_loop_without_a_key(monkeypatch):
    monkeypatch.setattr(agent, "MOCK_LLM", True)
    result = agent.run("How do I add a disk?", fake_search([[hit(DISKS.url)]]), load)
    assert (result.outcome, result.steps, result.tools_called) == ("answered", 2, ["search_articles"])
    assert result.prompt_tokens > 0


@pytest.mark.parametrize(
    ("outcome", "answered"), [("answered", True), ("escalated", False), ("step_cap", False)]
)
def test_endpoint_hands_off_unless_answered(monkeypatch, outcome, answered):
    result = agent.AgentResult(outcome=outcome, steps=2, answer="Yes [1]." if answered else None)
    monkeypatch.setattr(main, "require_provider", lambda: None)
    monkeypatch.setattr(main.agent, "run", lambda _: result)
    monkeypatch.setattr(main, "save_query", lambda *_: 9)
    reply_ = main.ask_agent(AskRequest(question="How do I add a disk?"), Response())

    assert (reply_.outcome, reply_.answered, reply_.steps) == (outcome, answered, 2)
    assert (reply_.handoff_url is None) == answered
