from types import SimpleNamespace

import pytest
from fastapi import Response
from groq import GroqError

from app import generate as g
from app import main
from app.retrieve import Article, window
from app.schemas import AskRequest
from ingest.embed import split

ARTICLES = [
    Article("https://x/docs/disks", "Disks", "text"),
    Article("https://x/docs/ssh", "SSH", "text"),
    Article("https://x/docs/custom-domains", "Custom Domains", "text"),
]


@pytest.mark.parametrize(
    ("raw", "clean", "cited"),
    [
        ("Yes [disks].", "Yes [1].", ["disks"]),
        ("Yes [ssh]. And [disks]. Also [ssh].", "Yes [1]. And [2]. Also [1].", ["ssh", "disks"]),
        ("Yes 【ssh†L3-L8】.", "Yes [1].", ["ssh"]),
        ("Yes [disks, ssh].", "Yes [1][2].", ["disks", "ssh"]),
        ("Yes [custom\u2011domains].", "Yes [1].", ["custom-domains"]),  # Non-breaking hyphen.
        ("Yes 【custom\u2011domains†L1】.", "Yes [1].", ["custom-domains"]),
        ("Yes *custom-domains*.", "Yes [1].", ["custom-domains"]),  # Wrong brackets.
        ("Yes (custom\u2011domains).", "Yes [1].", ["custom-domains"]),
        ("It is *ssh* [disks].", "It is *ssh* [1].", ["disks"]),  # Emphasis.
        ("Use [your-name] [ssh].", "Use [your-name] [1].", ["ssh"]),  # A placeholder.
        ("Use `[disks]` [ssh].", "Use `[disks]` [1].", ["ssh"]),  # Code.
        ("Yes.", "Yes.", []),
    ],
)
def test_cite(raw, clean, cited):
    answer, citations = g.cite(raw, ARTICLES)
    assert answer == clean
    assert [c.url.rsplit("/", 1)[-1] for c in citations] == cited
    assert [c.n for c in citations] == list(range(1, len(cited) + 1))


@pytest.mark.parametrize("reply", ["INSUFFICIENT", "An answer that cites nothing.", "", None])
def test_generate_refuses_unsupported_replies(monkeypatch, reply):
    message = SimpleNamespace(message=SimpleNamespace(content=reply), finish_reason="stop")
    create = lambda **_: SimpleNamespace(choices=[message])
    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(g, "client", lambda: fake)
    assert g.generate("question", ARTICLES) is None


def test_missing_key_is_a_provider_error(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(g, "_provider_ok", False)
    g.client.cache_clear()
    with pytest.raises(GroqError):
        g.require_provider()


@pytest.mark.parametrize("score", [0.1, 0.9])  # Even questions the score gate would stop.
def test_ask_returns_503_without_a_provider(monkeypatch, score):
    def fail():
        raise GroqError("no key")

    monkeypatch.setattr(main, "require_provider", fail)
    monkeypatch.setattr(main, "search", lambda _: [SimpleNamespace(score=score)])
    monkeypatch.setattr(main, "save_query", lambda *_: 7)
    response = Response()
    reply = main.ask(AskRequest(question="How do I add a disk?"), response)
    assert response.status_code == 503
    assert (reply.outcome, reply.answered) == ("llm_error", False)
    assert reply.handoff_url


def test_window_keeps_the_matching_passage():
    body = "a" * 20_000 + "NEEDLE" + "b" * 500
    assert "NEEDLE" in window(body, "NEEDLE", 9000)
    assert len(window(body, "NEEDLE", 9000)) == 9000
    assert window("short", "short", 9000) == "short"


def test_split_covers_the_text_with_bounded_overlapping_chunks():
    words = [f"word{i}" for i in range(2000)]
    chunks = split(" ".join(words))
    assert all(len(c) <= 1800 for c in chunks)
    assert set(" ".join(chunks).split()) == set(words)
    assert all(b.split()[0] in a.split() for a, b in zip(chunks, chunks[1:]))


def test_split_handles_text_without_any_breaks():
    assert all(len(c) <= 1800 for c in split("x" * 5000))
