import os

from pgvector.psycopg import register_vector
from psycopg.rows import namedtuple_row
from psycopg_pool import ConnectionPool

DATABASE_URL = os.environ.get(
    "DATABASE_URL", "postgresql://postgres:postgres@127.0.0.1:5432/helpdesk"
)

# Neon suspends after 5 idle minutes and drops its connections. min_size=0 lets
# it sleep, and check_connection replaces dead connections instead of failing.
pool = ConnectionPool(
    DATABASE_URL,
    min_size=0,
    max_size=5,
    max_idle=60,
    open=False,
    check=ConnectionPool.check_connection,
    configure=register_vector,
    # prepare_threshold=None keeps Neon's pooled (PgBouncer) endpoint working.
    kwargs={"autocommit": True, "row_factory": namedtuple_row, "prepare_threshold": None},
)
