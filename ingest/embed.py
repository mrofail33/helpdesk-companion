"""Chunk corpus/*.md, embed the chunks, and replace what the database holds.

    python -m ingest.embed

Embeddings are cached in .cache/ by content hash, so re-running only pays for
text that changed.
"""

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from app.db import DATABASE_URL
from app.embedding import MAX_TOKENS, MODEL_NAME, embed

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "corpus"
CACHE = ROOT / ".cache" / "embeddings.npz"
QUESTIONS = ROOT / "ingest" / "questions.jsonl"
CHUNK_CHARS = 1800
OVERLAP_CHARS = 200
BATCH = 32


def read_article(path: Path) -> tuple[str, str, str]:
    _, front_matter, body = path.read_text(encoding="utf-8").split("---\n", 2)
    meta = dict(line.split(": ", 1) for line in front_matter.strip().splitlines())
    return json.loads(meta["url"]), json.loads(meta["heading"]), body.strip()


def split(text: str, size: int = CHUNK_CHARS, overlap: int = OVERLAP_CHARS) -> list[str]:
    """Split at ~size chars, preferring a section, paragraph, line, then word break."""
    chunks, start = [], 0
    while len(text) - start > size:
        window = text[start : start + size]
        cut = size
        for separator in ("\n## ", "\n\n", "\n", " "):
            found = window.rfind(separator)
            if found > size // 2:
                cut = found
                break
        chunks.append(window[:cut].strip())
        # Start the overlap on a word boundary.
        back = start + cut - overlap
        space = re.search(r"\s", text[back : start + cut])
        start = back + (space.end() if space else 0)
    chunks.append(text[start:].strip())
    return [c for c in chunks if c]


def embed_cached(texts: list[str]) -> np.ndarray:
    tag = f"{MODEL_NAME}:{MAX_TOKENS}:"
    keys = [hashlib.sha256((tag + t).encode()).hexdigest() for t in texts]
    cache = dict(np.load(CACHE)) if CACHE.exists() else {}
    missing = {k: t for k, t in zip(keys, texts) if k not in cache}
    todo = list(missing.items())
    for i in range(0, len(todo), BATCH):
        batch = todo[i : i + BATCH]
        for (key, _), vector in zip(batch, embed([t for _, t in batch])):
            cache[key] = vector
    CACHE.parent.mkdir(exist_ok=True)
    np.savez(CACHE, **{k: cache[k] for k in set(keys)})
    print(f"{len(todo)} embedded, {len(texts) - len(todo)} from cache")
    return np.array([cache[k] for k in keys])


def read_questions(articles: list[tuple]) -> list[tuple]:
    """(url, question, passage) for every customer question about a current article."""
    bodies = {url: body for url, _, body in articles}
    sections = [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines()]
    return [
        (s["url"], question, bodies[s["url"]][s["start"] : s["start"] + CHUNK_CHARS])
        for s in sections
        if s["url"] in bodies
        for question in s["questions"]
    ]


def insert(cur: psycopg.Cursor, sql: str, rows: list[tuple]) -> None:
    for i in range(0, len(rows), BATCH):
        cur.executemany(sql, rows[i : i + BATCH])


def main() -> None:
    articles = [read_article(path) for path in sorted(CORPUS.glob("*.md"))]
    chunks = [(url, heading, chunk) for url, heading, body in articles for chunk in split(body)]
    questions = read_questions(articles)
    headings = {url: heading for url, heading, _ in articles}

    # The article title gives chunks and questions the context they would lack alone.
    vectors = embed_cached(
        [f"{heading}\n\n{chunk}" for _, heading, chunk in chunks]
        + [f"{headings[url]}: {question}" for url, question, _ in questions]
    )
    chunk_rows = [(*row, vec) for row, vec in zip(chunks, vectors)]
    question_rows = [(*row, vec) for row, vec in zip(questions, vectors[len(chunks) :])]

    # One transaction: readers see the old corpus or the new one, never half.
    with psycopg.connect(DATABASE_URL) as conn:
        conn.execute((ROOT / "app" / "schema.sql").read_text(encoding="utf-8"))
        register_vector(conn)
        conn.execute("DELETE FROM articles")
        conn.execute("DELETE FROM chunks")
        conn.execute("DELETE FROM questions")
        with conn.cursor() as cur:
            insert(
                cur, "INSERT INTO articles (source_url, heading, body) VALUES (%s, %s, %s)", articles
            )
            insert(
                cur,
                "INSERT INTO chunks (source_url, heading, body, embedding) VALUES (%s, %s, %s, %s)",
                chunk_rows,
            )
            insert(
                cur,
                "INSERT INTO questions (source_url, question, passage, embedding)"
                " VALUES (%s, %s, %s, %s)",
                question_rows,
            )
    # Deleted rows stay in the HNSW indexes, crowding out live ones, until a vacuum.
    with psycopg.connect(DATABASE_URL, autocommit=True) as conn:
        conn.execute("VACUUM ANALYZE chunks, questions")
    print(f"{len(articles)} articles, {len(chunks)} chunks, {len(questions)} questions")


if __name__ == "__main__":
    main()
