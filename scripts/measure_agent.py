"""Measure cost and latency of /ask/agent on a fixed question sample, and print docs/cost.md tables.

    python scripts/measure_agent.py --input-price 0.10 --output-price 0.50 > docs/cost.md

Prices are USD per million tokens. Take them from the provider's pricing page on the day you run
this, and they're printed with the results. The sample is eval/holdout.jsonl (or --sample), asked
in file order, one at a time, so runs are comparable. Standard library only.
"""

import argparse
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def ask(api: str, question: str) -> tuple[dict, float]:
    request = urllib.request.Request(
        f"{api}/ask/agent",
        data=json.dumps({"question": question}).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            body = json.load(response)
    except urllib.error.HTTPError as error:
        # The API answers a failed model call with a 503 whose body still carries the outcome
        # (llm_error). Count it as a result instead of abandoning the run.
        body = json.load(error)
    return body, time.perf_counter() - started


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(p / 100 * (len(ordered) - 1)))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--sample", default=str(ROOT / "eval" / "holdout.jsonl"))
    parser.add_argument("--input-price", type=float, required=True, help="USD per 1M prompt tokens")
    parser.add_argument("--output-price", type=float, required=True, help="USD per 1M completion tokens")
    parser.add_argument("--model", default="openai/gpt-oss-20b", help="Only printed, for the record.")
    parser.add_argument("--pause", type=float, default=0.0, help="Seconds between requests (rate limits).")
    args = parser.parse_args()

    questions = [json.loads(line)["question"] for line in open(args.sample) if line.strip()]
    rows = []
    for n, question in enumerate(questions, start=1):
        body, seconds = ask(args.api, question)
        cost = (body["prompt_tokens"] * args.input_price + body["completion_tokens"] * args.output_price) / 1e6
        rows.append({**body, "question": question, "client_seconds": seconds, "cost": cost})
        print(f"{n}/{len(questions)} {body['outcome']} {seconds:.2f}s", file=sys.stderr)
        time.sleep(args.pause)

    latency = [r["client_seconds"] for r in rows]
    costs = [r["cost"] for r in rows]
    outcomes = {o: sum(r["outcome"] == o for r in rows) for o in dict.fromkeys(r["outcome"] for r in rows)}

    print("# Agent cost and latency\n")
    print(f"Measured {date.today()} with `scripts/measure_agent.py` against `{args.api}`.")
    print(f"Model `{args.model}`; prices ${args.input_price}/M prompt tokens, ${args.output_price}/M completion tokens.")
    print(f"Sample: `{Path(args.sample).name}`, {len(rows)} questions, asked one at a time in file order.\n")
    print("## Summary\n")
    print("| Metric | Value |\n| --- | --- |")
    print(f"| Outcomes | {', '.join(f'{k} {v}' for k, v in outcomes.items())} |")
    print(f"| Model calls per request | mean {statistics.mean(r['steps'] for r in rows):.2f}, max {max(r['steps'] for r in rows)} |")
    print(f"| Prompt tokens per request | mean {statistics.mean(r['prompt_tokens'] for r in rows):,.0f} |")
    print(f"| Completion tokens per request | mean {statistics.mean(r['completion_tokens'] for r in rows):,.0f} |")
    print(f"| Cost per request | mean ${statistics.mean(costs):.5f}, max ${max(costs):.5f} |")
    print(f"| Cost per 1,000 requests | ${statistics.mean(costs) * 1000:.2f} |")
    print(f"| Latency (client) | p50 {percentile(latency, 50):.2f}s, p95 {percentile(latency, 95):.2f}s |\n")
    if outcomes.get("llm_error"):
        print(f"{outcomes['llm_error']} request(s) ended in llm_error (the provider rejected the call). The API reports no tokens for them, so they add nothing to the cost figures above.\n")
    print("## Per request\n")
    print("| # | Outcome | Calls | Tools | Prompt tok | Completion tok | Cost (USD) | Latency (s) |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for n, r in enumerate(rows, start=1):
        print(
            f"| {n} | {r['outcome']} | {r['steps']} | {', '.join(r['tools_called']) or '-'} | "
            f"{r['prompt_tokens']:,} | {r['completion_tokens']:,} | {r['cost']:.5f} | {r['client_seconds']:.2f} |"
        )


if __name__ == "__main__":
    main()
