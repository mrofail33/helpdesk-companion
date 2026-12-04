"""Write likely customer questions for every article, into ingest/questions.jsonl.

Customers say "my release broke" where the docs say "rollbacks". embed.py indexes
these questions next to the article text, which closes that gap without an extra
LLM call per customer question.

The output is committed, so this only needs to run when articles are added. It uses
a local Ollama model because the whole corpus would take days on Groq's free tier.
It skips sections it has already done, so it can be stopped and resumed.

    python -m ingest.expand
"""

import json
import os
from pathlib import Path

import httpx

from ingest.embed import CORPUS, QUESTIONS, read_article, split

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
MODEL = os.environ.get("EXPAND_MODEL", "qwen3:14b")
SECTION_CHARS = 5400
PER_SECTION = 8

PROMPT = """\
Below is a section of the help article "{heading}".

Write {n} different questions that customers would ask support and that this section answers.
Customers have not read the article and don't know its terms, so describe the situation, problem or
goal in everyday words. Keep each question under 20 words. Cover different parts of the section.

<section>
{section}
</section>"""

SCHEMA = {
    "type": "object",
    "properties": {"questions": {"type": "array", "items": {"type": "string"}}},
    "required": ["questions"],
}


def write_questions(heading: str, section: str) -> list[str]:
    response = httpx.post(
        f"{OLLAMA_URL}/api/chat",
        timeout=300,
        json={
            "model": MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": PROMPT.format(heading=heading, section=section, n=PER_SECTION),
                }
            ],
            "format": SCHEMA,
            "stream": False,
            "think": False,
            "options": {"temperature": 0.3, "num_ctx": 4096, "num_predict": 400},
        },
    )
    return json.loads(response.raise_for_status().json()["message"]["content"])["questions"]


def main() -> None:
    done = set()
    if QUESTIONS.exists():
        rows = [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines()]
        done = {(row["url"], row["start"]) for row in rows}

    todo = []
    for path in sorted(Path(CORPUS).glob("*.md")):
        url, heading, body = read_article(path)
        for section in split(body, SECTION_CHARS, 200):
            start = body.find(section)
            if (url, start) not in done:
                todo.append((url, heading, start, section))

    failed = 0
    with QUESTIONS.open("a", encoding="utf-8", newline="\n") as out:
        for i, (url, heading, start, section) in enumerate(todo, 1):
            try:
                questions = write_questions(heading, section)
            except json.JSONDecodeError:  # The reply was cut off. A re-run retries it.
                failed += 1
                continue
            out.write(json.dumps({"url": url, "start": start, "questions": questions}) + "\n")
            out.flush()
            print(f"{i}/{len(todo)} {url}", flush=True)
    print(f"done, {failed} failed" + (" (run again to retry them)" if failed else ""))


if __name__ == "__main__":
    main()
