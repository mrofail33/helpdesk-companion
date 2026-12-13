# Agent cost and latency

**Not measured yet.** This file is replaced by the output of `scripts/measure_agent.py`, run once against a live instance with the real model. No numbers here until that run.

## How to measure

1. Start the service with a real `GROQ_API_KEY` and an ingested database (see "Run it locally" in the README). Not `MOCK_LLM=1`: mocked replies have no real token counts or model latency.
2. Look up the current price per million prompt and completion tokens for the model on the provider's pricing page.
3. Run, from the repo root:

   ```bash
   python scripts/measure_agent.py --input-price <prompt $/M> --output-price <completion $/M> --pause 8 > docs/cost.md
   ```

   `--pause 8` keeps the run inside Groq's free-tier token-per-minute limit. The sample is the 40 questions in `eval/holdout.jsonl`, asked one at a time in file order, so a re-run is comparable.

## What the table reports

- **Outcomes:** answered, insufficient (the model's answer couldn't be tied to an article it was shown), escalated (the model called `escalate_to_human`), step_cap (no final answer within `AGENT_MAX_STEPS` model calls, default 4).
- **Per request:** model calls, tools called, prompt and completion tokens, and cost, from the provider's reported token usage at the prices given.
- **Latency:** p50 and p95 as seen by the client, including every model call and search in the loop.
