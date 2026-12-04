"""Crawl Render's public docs into corpus/*.md.

Same-origin only: every URL comes from the docs sitemap and must live under
https://render.com/docs. Render serves each article as Markdown at {url}.md, so
there is no nav or footer markup to strip, only a few boilerplate lines.

    python -m ingest.fetch
"""

import json
import re
import sys
import time
from pathlib import Path

import httpx

ORIGIN = "https://render.com"
SITEMAP = f"{ORIGIN}/docs/sitemap.xml"
CORPUS = Path(__file__).resolve().parent.parent / "corpus"
DELAY_SECONDS = 0.3


def article_urls(client: httpx.Client) -> list[str]:
    xml = client.get(SITEMAP).raise_for_status().text
    urls = re.findall(r"<loc>([^<]+)</loc>", xml)
    return sorted({u for u in urls if u.startswith(f"{ORIGIN}/docs/")})


def clean(markdown: str) -> tuple[str, str]:
    """Return (heading, body) with boilerplate removed and links flattened."""
    title = re.search(r"^# (.+)$", markdown, re.M)
    heading = title.group(1).split(" — ")[0].strip() if title else ""
    body = re.sub(r"^> For the complete documentation index.*\n?", "", markdown, flags=re.M)
    body = re.sub(r"^\s*\[image: [^\]]*\]\s*$", "", body, flags=re.M)
    body = re.sub(r"\[([^\]]+)\]\((?:<[^>]*>|[^)]*)\)", r"\1", body)
    # Pages end with definitions of shared terms, which would rank as if they were articles.
    body = re.sub(r"\n-{3,}\s+#+ Appendix: Glossary definitions.*", "", body, flags=re.S)
    body = re.sub(r"\n{3,}", "\n\n", body)
    return heading, body.strip()


def main() -> None:
    CORPUS.mkdir(exist_ok=True)
    failed = []
    with httpx.Client(
        follow_redirects=True, timeout=30, headers={"User-Agent": "helpdesk-companion/1.0"}
    ) as client:
        urls = article_urls(client)
        for url in urls:
            path = CORPUS / f"{url.removeprefix(f'{ORIGIN}/docs/').replace('/', '__')}.md"
            if path.exists():
                continue
            response = client.get(f"{url}.md")
            if response.status_code != 200 or not response.text.lstrip().startswith("#"):
                failed.append(f"{url} ({response.status_code})")
                continue
            heading, body = clean(response.text)
            # JSON strings are valid YAML, so this front matter needs no YAML library.
            path.write_text(
                f"---\nurl: {json.dumps(url)}\nheading: {json.dumps(heading)}\n---\n{body}\n",
                encoding="utf-8",
                newline="\n",
            )
            time.sleep(DELAY_SECONDS)

    print(f"{len(list(CORPUS.glob('*.md')))} articles in {CORPUS.name}/ ({len(urls)} in sitemap)")
    if failed:
        sys.exit("Failed:\n  " + "\n  ".join(failed))


if __name__ == "__main__":
    main()
