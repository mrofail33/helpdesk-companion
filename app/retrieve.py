from typing import NamedTuple

from app.db import pool
from app.embedding import embed

TOP_K = 5
SCORE_THRESHOLD = 0.30  # See "Why the threshold is 0.30" in the README.

ARTICLE_CHARS = 9000
CONTEXT_CHARS = 2 * ARTICLE_CHARS

# An article's score is the average of its best-matching text and its best-matching
# customer question (see ingest/expand.py). `body` is whichever passage matched better.
# This scans every row on purpose: a few thousand vectors take milliseconds, and an
# approximate index can't rank by a combined score.
SEARCH_SQL = """
WITH text_match AS (
  SELECT DISTINCT ON (source_url) source_url, heading, body, 1 - (embedding <=> %(v)s::vector) AS score
  FROM chunks ORDER BY source_url, embedding <=> %(v)s::vector
), question_match AS (
  SELECT DISTINCT ON (source_url) source_url, passage, 1 - (embedding <=> %(v)s::vector) AS score
  FROM questions ORDER BY source_url, embedding <=> %(v)s::vector
)
SELECT t.source_url, t.heading,
       CASE WHEN q.score > t.score THEN q.passage ELSE t.body END AS body,
       (t.score + coalesce(q.score, t.score)) / 2 AS score
FROM text_match t LEFT JOIN question_match q USING (source_url)
ORDER BY score DESC LIMIT %(k)s
"""


class Article(NamedTuple):
    url: str
    heading: str
    body: str

    @property
    def slug(self) -> str:
        return self.url.rsplit("/", 1)[-1]


def search(question: str) -> list:
    """The best-matching articles, best first, each with the passage that matched."""
    vec = embed([question])[0]
    with pool.connection() as conn:
        return conn.execute(SEARCH_SQL, {"v": vec, "k": TOP_K}).fetchall()


def window(body: str, passage: str, size: int = ARTICLE_CHARS) -> str:
    """Cut a long article to `size` chars around the passage that matched.

    Cutting from the top would often drop the very passage that was retrieved.
    """
    middle = max(body.find(passage), 0) + len(passage) // 2
    start = max(0, min(middle - size // 2, len(body) - size))
    return body[start : start + size]


def load_articles(hits: list) -> list[Article]:
    """The full articles behind the hits, best first, up to CONTEXT_CHARS in total."""
    with pool.connection() as conn:
        rows = conn.execute(
            "SELECT source_url, body FROM articles WHERE source_url = ANY(%s)",
            ([hit.source_url for hit in hits],),
        ).fetchall()
    bodies = {row.source_url: row.body for row in rows}

    articles, used = [], 0
    for hit in hits:
        body = window(bodies[hit.source_url], hit.body)
        if used + len(body) > CONTEXT_CHARS:
            break
        used += len(body)
        articles.append(Article(hit.source_url, hit.heading, body))
    return articles
