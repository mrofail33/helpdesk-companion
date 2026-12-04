CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS articles (
  source_url text PRIMARY KEY,
  heading text NOT NULL,
  body text NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
  id bigserial PRIMARY KEY,
  source_url text NOT NULL,
  heading text,
  body text NOT NULL,
  embedding vector(384) NOT NULL
);

-- Questions a customer might ask, written at ingest by ingest/expand.py.
CREATE TABLE IF NOT EXISTS questions (
  id bigserial PRIMARY KEY,
  source_url text NOT NULL,
  question text NOT NULL,
  passage text NOT NULL, -- The part of the article that answers it.
  embedding vector(384) NOT NULL
);

-- HNSW finds candidate articles, then source_url fetches all their rows for exact scoring.
CREATE INDEX IF NOT EXISTS chunks_embedding ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS questions_embedding ON questions USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_source_url ON chunks (source_url);
CREATE INDEX IF NOT EXISTS questions_source_url ON questions (source_url);

CREATE TABLE IF NOT EXISTS queries (
  id bigserial PRIMARY KEY,
  question text NOT NULL,
  answered boolean NOT NULL,
  top_score real NOT NULL,
  created_at timestamptz DEFAULT now()
);

CREATE TABLE IF NOT EXISTS feedback (
  id bigserial PRIMARY KEY,
  query_id bigint REFERENCES queries(id),
  vote smallint NOT NULL,
  note text
);
