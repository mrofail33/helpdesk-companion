# helpdesk-companion

[![CI](https://github.com/mrofail33/helpdesk-companion/actions/workflows/ci.yml/badge.svg)](https://github.com/mrofail33/helpdesk-companion/actions/workflows/ci.yml)

A support chat that answers only from ingested help articles, cites every answer, and hands off to a person when the articles don't cover the question. The corpus is Render's public docs (222 articles). This project is not affiliated with Render.

**Live demo:** https://helpdesk-companion.onrender.com (the first visit can take a minute while the free server wakes up)

## Results

| Metric | Target | Result | Status |
| --- | --- | --- | --- |
| hit@3 | 85% | **90.0%** (27 of 30) | Final. No LLM involved |
| Groundedness | 95% | **95.5%** | Provisional |
| Fallback accuracy | 80% | **100%** (10 of 10) | Provisional |

**Provisional** means measured with `qwen3:14b`, a local stand-in that also graded its own answers. Run the eval with `gpt-oss-20b` on Groq and replace these numbers. Two numbers without targets: 93.3% of answerable questions got an answer, and all of those answers cited the expected article.

**Expect lower retrieval on new questions.** On a second, blunter set of 30 ([`eval/holdout.jsonl`](eval/holdout.jsonl)), hit@3 is **73.3%**. Retrieval options were chosen on the gold set, not on this one.

The corpus target was 220 articles. All 222 are kept: none are duplicates, index pages or changelogs.

### Retrieval latency

`/ask` response time with **generation mocked** (`MOCK_LLM=1`), so this is the retrieval path and not what a user waits for a real answer. 50 users for 2 minutes, about 24 questions a second, on a local machine with a local database:

| | p50 | p95 | p99 |
| --- | --- | --- | --- |
| Before | 39 ms | 52 ms | 110 ms |
| HNSW index | 20 ms | 27 ms | 53 ms |
| HNSW index + embedding cache | **17 ms** | **24 ms** | **48 ms** |

hit@3 did not change. The cache only helps when a question is repeated word for word, and half of the test's questions come from a list of 30, so expect less from it on real traffic. The index step includes plain indexes on `source_url`. At this corpus size Postgres uses HNSW for the 3,680 customer questions and still scans the 1,263 chunks.

### About the gold set

[`eval/gold.jsonl`](eval/gold.jsonl) has 30 answerable and 10 deliberately unanswerable questions. It was written before retrieval was built. A later audit replaced 14 questions that reused their article's wording or could be answered by two articles. The replacements were written from the articles, without checking what retrieval returned.

## Agent and tool calling

`POST /ask/agent` is a second path to an answer ([`app/agent.py`](app/agent.py)). Instead of retrieving once and then asking the model, it gives the model two tools and lets it decide:

- **`search_articles(query)`** runs the same retrieval as `/ask`, with the model's own wording. It can search again if the first results miss. Results below the 0.30 threshold come back as "no article matches", not as text the model could lean on. Article numbers stay the same across searches, so citations stay correct.
- **`escalate_to_human(reason)`** ends the request with a handoff and the model's one-line reason.

The loop is capped at `AGENT_MAX_STEPS` model calls (default 4). If the model hasn't answered by then, the question goes to a person. Unknown tools and malformed arguments are rejected back to the model, never run. The answer rules match `/ask`: an answer that cites no article it was shown is refused and handed off.

Every response reports its model calls, tools called, prompt and completion tokens, and time, and `helpdesk_agent_steps` records calls per request in Prometheus. [`docs/cost.md`](docs/cost.md) is where measured cost and latency per request go. It is **not measured yet**: it needs one run of [`scripts/measure_agent.py`](scripts/measure_agent.py) against a live instance with the real model.

[`tests/test_agent.py`](tests/test_agent.py) drives the loop with a scripted fake model: search then answer, stable numbering across two searches, escalation, the step cap, a low-score search, refused unsupported answers, and rejected tool calls.

## How it works

```
question ─► embed (MiniLM, CPU) ─► pgvector: best 5 articles, scored on their
                                   text and on likely customer questions
                                        │
              best score < 0.30 ────────┼──► handoff, LLM never called
                                        ▼
                     load the whole articles (up to 18,000 characters)
                                        ▼
                              Groq gpt-oss-20b
                                        │
               says INSUFFICIENT, or matches no article ──► handoff
                                        ▼
                         answer with [n] citations
```

Every question is saved to `queries`. Handoffs are saved with `answered = false` and logged with the reason. If no LLM provider is usable (missing key, unreachable API, unknown model), the API logs a critical warning at startup and `/ask` returns 503 with a handoff. To see what the articles are missing:

```sql
SELECT question, top_score, created_at FROM queries WHERE NOT answered ORDER BY created_at DESC;
```

| Endpoint | Purpose |
| --- | --- |
| `POST /ask` | Answer with citations, or a handoff |
| `POST /search` | Retrieval only. The eval uses it to score retrieval without LLM calls |
| `POST /feedback` | Thumbs up or down, with an optional note |
| `GET /metrics` | Prometheus metrics |
| `GET /healthz` | Health check. It skips the database so that it doesn't keep Neon awake |

### Why the threshold is 0.30

The threshold is a cheap first filter, not the only one. Questions that pass it can still be refused by the model.

| Threshold | Answerable questions kept | Unanswerable stopped before the LLM |
| --- | --- | --- |
| 0.25 | 30/30 | 2/10 |
| **0.30** | **30/30** | **4/10** |
| 0.35 | 26/30 | 7/10 |
| 0.40 | 23/30 | 7/10 |

0.30 is the highest of these that loses no answerable question. The six unanswerable questions that get through were all refused by the model. A higher threshold would only save LLM calls, at the cost of real answers.

### Choices that aren't obvious

- **Likely customer questions are indexed next to the articles.** Customers say "my release broke" where the docs say "rollbacks". [`ingest/expand.py`](ingest/expand.py) has a local model write 8 questions per section, once. This moved hit@3 from 83.3% to 90.0%, and from 63.3% to 73.3% on the held-out set. Keyword search and other small embedding models were tried and did worse or no better.
- **The vector index only picks candidates.** An approximate index can't rank by the combined score, so HNSW finds the nearest chunks and questions, and their articles are then scored exactly. On all 80 eval questions the top 5 results are the same as with a full scan.
- **MiniLM runs on ONNX Runtime, not PyTorch.** The vectors are the same. With PyTorch, 30 simultaneous questions ran the container out of Render free's 512 MB.
- **512-token embeddings.** MiniLM reads only 256 tokens by default, which would ignore the second half of an 1,800-character chunk.
- **Every answer shows a source, even when the model forgets.** `gpt-oss-20b` often writes a correct answer without citing it, and a strict JSON schema didn't stop that: Groq rejected three of five replies for leaving out the field. So when a citation is missing, the app matches the answer's wording to the supplied articles. On 82 answers with known sources, plain word overlap agreed with the model's own citation 91% of the time. If no article matches well, the user gets a handoff.
- **The model gets whole articles, not chunks.** Articles over 12,000 characters are cut around the matching passage, because cutting from the top can remove it. 
- **The judge sees the same text as the model.** It therefore can't notice a wrong citation, so the eval reports `citation_accuracy` separately.

## Run it locally

Needs Python 3.12, Node 22+ and Docker. PowerShell:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-dev.txt

docker compose up -d --wait db
python -m ingest.fetch    # crawl the docs into corpus/ (a few minutes)
python -m ingest.embed    # chunk, embed, load (a few minutes, cached afterwards)

npm --prefix web ci
npm --prefix web run build

$env:GROQ_API_KEY = "..."
uvicorn app.main:app      # http://127.0.0.1:8000
```

On Windows, keep the project in a short path. psycopg fails to load with "filename or extension is too long" in deeply nested folders.

| Variable | Default |
| --- | --- |
| `GROQ_API_KEY` | required for answers |
| `DATABASE_URL` | the `db` container |
| `LLM_MODEL` | `openai/gpt-oss-20b` |
| `HANDOFF_URL` | `https://render.com/contact` |

## Evaluate

With the API running:

```powershell
node eval/run_eval.mjs --retrieval-only   # free, run after every retrieval change (add --holdout for the second set)
node eval/run_eval.mjs                    # all metrics, needs GROQ_API_KEY
```

Groq's free tier allows 8K tokens a minute and **200K a day**. One uncached run needs about 235K with the local model, so it takes **two days** on the free tier: it stops when the limit is reached, and running it again the next day resumes. An answer uses about 3,700 tokens, which limits the live site to roughly 50 answers a day.

The eval's questions are saved to `queries` like any others, so run it against a local database.

Unit tests: `python -m pytest`.

Load test, with the LLM mocked so that it can't use up the Groq quota (it refuses to run otherwise). It saves its questions to `queries`, so use a local database:

```powershell
$env:MOCK_LLM = "1"; uvicorn app.main:app
locust --headless -u 50 -r 10 -t 2m --host http://127.0.0.1:8000    # in a second terminal
```

## Monitor

`docker compose up -d` also starts Grafana ([usage](http://localhost:3001/d/helpdesk), [latency, fallbacks, thumbs-down and tokens](http://localhost:3001/d/observability)), [Prometheus](http://localhost:9090) and [Alertmanager](http://localhost:9093). Alerts cover downtime, LLM errors, a high handoff rate, slow answers and slow retrieval. Add a receiver in `monitoring/alertmanager.yml` to be notified.

## Limitations

- **Two of the three headline metrics are provisional.** Groundedness and fallback accuracy were measured with `qwen3:14b`, a local stand-in that also graded its own answers, not with the production model (`gpt-oss-20b`). Only hit@3 is final.
- **Retrieval is weaker on unseen phrasing.** hit@3 is 90% on the gold set the retrieval options were tuned on and 73% on the held-out set.
- **One documentation set.** Every tuning choice (the 0.30 threshold, 8 generated questions per section, whole-article context) was made on Render's docs. Another corpus would need its own eval before trusting any of them.
- **Free-tier limits.** Groq's daily token cap allows roughly 50 answers a day on the live site, and the server sleeps after 15 idle minutes.
- **Citations can be inferred.** When the model forgets to cite, the app picks the source by word overlap, which agreed with the model's own citation 91% of the time.
- **The agent path is unmeasured.** `/ask/agent` is tested with a scripted model, not yet evaluated with the real one. Its cost and latency table in `docs/cost.md` is empty until the measurement run, and the eval still scores `/ask`.
- **No login and no rate limiting.** It is a demo, not a production support system.

## Next

- Rerun the full eval with `gpt-oss-20b` on Groq and replace the provisional numbers.
- Grow the held-out set, and tune only against it from now on.
- Add rate limiting on `/ask` before sharing the live link more widely.



1. Create a Neon project and copy its connection string.
2. Load the articles from your machine: set `DATABASE_URL` to that string and run `python -m ingest.embed`.
3. Push this folder to its own Git repository. In Render, choose **New > Blueprint**, select the repository, and enter `DATABASE_URL` and `GROQ_API_KEY`.

The container peaked at about 275 MB (see [`docs/postmortem-out-of-memory.md`](docs/postmortem-out-of-memory.md) for the crash this fixed) in a local load test capped at Render free's 512 MB and a tenth of a CPU, and started in 9 seconds. The service sleeps after 15 idle minutes, so open the URL before you share it.

## License

MIT. See [LICENSE](LICENSE).
