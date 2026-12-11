# Postmortem: out-of-memory crash under load

**Service:** helpdesk-companion API (FastAPI on Render free: 512 MB, 0.1 CPU). **Author:** Michael Rofail. **Written:** 2026-12-11. **Severity:** development-time, with no users affected. The live demo was not public yet.

## Provenance: what this document can and cannot show

The crash and its fix both happened before this repository's first commit. `51e5cf7` (2026-12-03) already contains the fixed embedding code, so the git history cannot show the broken version or when it broke. This document therefore uses three sources:

- **Code and commits:** the fix as it exists, with file references.
- **The README:** the post-fix measurement of a ~275 MB peak and a 9-second start in a local load test capped at 512 MB and 0.1 CPU.
- **The author's own record of the incident:** marked *(author's account)* below. Nothing in the repository records it.

## Summary

Under concurrent questions, the API process exceeded the 512 MB memory limit and was killed. The embedding model was the cause. Its runtime footprint was too large for the container, and simultaneous requests each ran an embedding batch at the same time, multiplying peak memory. The fix moved inference to ONNX Runtime, serialized embedding batches, and baked the model into the image, so startup does no download and no first-request load.

## Timeline

| When | What | Source |
| --- | --- | --- |
| Before 2026-12-03 | Under load, the process exceeded 512 MB and was killed. Startup took about 72 seconds. | *(author's account; not recorded in the repo)* |
| Before 2026-12-03 | Embedding moved to ONNX Runtime with a single batch lock, the memory arena disabled and one thread. The model is baked into the Docker image and warmed at startup. | Code as of `51e5cf7` |
| 2026-12-03 | First commit, with the fix in place. README records a ~275 MB peak and a 9 s start under the 512 MB / 0.1 CPU cap. | `51e5cf7`, `README.md` |
| 2026-12-04 | 50-user Locust load test with the LLM mocked; HNSW indexes and a cache for question embeddings added. | `8b1b498`, `locustfile.py` |
| 2026-12-10 | CI added: unit tests and web build on every push. | `24c9ee2` |

## Impact

The service could not stay up on its target host under concurrent use. Nobody outside development was affected. The live demo link was added after the fix (`22e1993`).

## Root cause

Two things together, both visible in what the fix changed:

1. **The embedding runtime's baseline memory.** `app/embedding.py` says it outright: *"without PyTorch the service fits comfortably in Render free's 512 MB."* The model, all-MiniLM-L6-v2, is small. The PyTorch runtime that `sentence-transformers` loads around it is not. `requirements.txt` has no PyTorch.
2. **Unserialized batches.** Each concurrent `/ask` embedded its question at the same time, so peak memory grew with concurrency. The fix's comment: *"One batch at a time, so a burst of questions can't multiply memory use."* (`app/embedding.py`, `_lock`)

Slow startup had a separate cause: the model was fetched and loaded on demand. The Dockerfile now downloads it at build time (`RUN python -c "from app.embedding import load; load()"`, then `HF_HUB_OFFLINE=1`), and the app warms it before serving (`app/main.py`, `embed(["warm up"])`).

## Remediation (done)

- ONNX Runtime with the same vectors as sentence-transformers, and no PyTorch (`app/embedding.py`, `requirements.txt`).
- One embedding batch at a time (`_lock`), `enable_cpu_mem_arena = False`, `EMBED_THREADS=1` in the image.
- Model baked into the image and warmed at startup.
- Since then, question embeddings are cached (`embed_question`, `lru_cache(maxsize=1024)`, about 1.5 MB when full), so repeated questions skip inference entirely (`8b1b498`).

## The missing alert

No alert watches memory. `monitoring/alerts.yml` covers downtime, LLM errors, the handoff rate and slow answers, and `docker-compose/alert.rules.yml` covers fallback rate and slow retrieval. None of them would have warned before the limit was reached. The out-of-memory kill would surface only as `HelpdeskDown` after the process had already died. The alert that would have caught it alerts on `process_resident_memory_bytes`, which `prometheus_client` already exports, staying above 80% of the 512 MB limit for 5 minutes.

## The load test that covers it

`locustfile.py` runs 50 users against `/ask` with the LLM mocked (`MOCK_LLM=1`; it refuses to run against a real model). Half the questions repeat and half are drawn from about 3,000 others, so both cache hits and fresh embeddings run concurrently. That is the condition that caused the crash. It is run by hand, not in CI, and it reports latency and errors, not memory: memory has to be read from the container while it runs.

## Action items

| Action | Status |
| --- | --- |
| Memory alert on `process_resident_memory_bytes` > 80% of the limit for 5 minutes, verified by forcing it | Open |
| Record peak RSS in the load test's output so a regression shows in the numbers | Open |
| Run the load test against the built image in CI with a 512 MB memory cap | Open |
