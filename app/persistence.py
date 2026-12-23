"""Optional Neon/Postgres persistence via DATABASE_URL.

Behaviour:
- DATABASE_URL unset  -> in-memory store, exactly as before (zero setup).
- DATABASE_URL set    -> tickets/escalation queue, traces (conversations)
  and refund requests persist in Postgres as JSONB documents
  (one table per entity type: id + payload JSONB + updated_at).
  Tables are auto-created on startup (CREATE TABLE IF NOT EXISTS).
- DATABASE_URL set but the connection fails at startup -> log a clear
  warning (never including the URL or credentials) and fall back to
  in-memory rather than crash. The demo keeps running; data just will
  not survive a restart. Check the DATABASE_URL and redeploy/restart.

The connection string is read only from the environment; nothing is
hardcoded. Both postgres:// and postgresql:// schemes are accepted
(psycopg wants postgresql://, some providers hand out postgres://).

NOTE: this Postgres path is written carefully and unit-tested with a
fake connection, but it has NOT been tested against a live Neon
database. See README.
"""
import json
import logging
import os

logger = logging.getLogger(__name__)

TABLES = {
    "tickets": "support_tickets",
    "traces": "support_traces",
    "refunds": "support_refund_requests",
}


def normalize_database_url(url):
    """postgres:// -> postgresql:// (psycopg/libpq spelling)."""
    if url and url.startswith("postgres://"):
        return "postgresql://" + url[len("postgres://"):]
    return url


def payload_to_json(payload):
    """Serialise an entity dict for the JSONB column."""
    return json.dumps(payload, ensure_ascii=False, default=str)


def payload_from_json(value):
    """Parse a JSONB value back to a dict.

    psycopg returns JSONB already decoded as a dict; accept a JSON
    string too so the round-trip is testable without a live database.
    """
    if isinstance(value, dict):
        return value
    return json.loads(value)


class PostgresBackend:
    """JSONB document store over psycopg (v3).

    `connect_factory` is injectable so unit tests can use a fake
    connection — no live database needed.
    """

    def __init__(self, database_url, connect_factory=None):
        self._url = normalize_database_url(database_url)
        self._connect_factory = connect_factory  # None -> real psycopg

    def _connect(self):
        if self._connect_factory is not None:
            return self._connect_factory(self._url)
        import psycopg  # lazy: demo runs without psycopg installed

        return psycopg.connect(self._url, connect_timeout=10)

    # ---- schema ------------------------------------------------------
    def init_schema(self):
        with self._connect() as conn:
            with conn.cursor() as cur:
                for table in TABLES.values():
                    cur.execute(
                        f"CREATE TABLE IF NOT EXISTS {table} ("
                        "id TEXT PRIMARY KEY, "
                        "payload JSONB NOT NULL, "
                        "updated_at TIMESTAMPTZ NOT NULL DEFAULT now())"
                    )
            conn.commit()

    # ---- writes --------------------------------------------------------
    def _upsert(self, table, entity_id, payload):
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"INSERT INTO {table} (id, payload, updated_at) "
                    "VALUES (%s, %s::jsonb, now()) "
                    "ON CONFLICT (id) DO UPDATE SET "
                    "payload = EXCLUDED.payload, updated_at = now()",
                    (entity_id, payload_to_json(payload)),
                )
            conn.commit()

    def save_ticket(self, ticket):
        self._upsert(TABLES["tickets"], ticket["id"], ticket)
        refund = ticket.get("refund")
        if refund:
            # Refund requests also get their own row so they can be
            # queried/audited independently of the ticket document.
            self._upsert(TABLES["refunds"], ticket["id"],
                         {"ticket_id": ticket["id"], **refund})

    def save_trace(self, trace):
        self._upsert(TABLES["traces"], trace["id"], trace)

    # ---- reads ---------------------------------------------------------
    def _load(self, table):
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(f"SELECT payload FROM {table}")
                rows = cur.fetchall()
        items = [payload_from_json(row[0]) for row in rows]
        # Zero-padded sequential ids (TKT-0001, TRC-0001) sort correctly.
        items.sort(key=lambda item: item.get("id", ""))
        return items

    def load_all(self):
        """Return (tickets, traces) persisted from previous runs."""
        return self._load(TABLES["tickets"]), self._load(TABLES["traces"])


def build_store(database_url=None, connect_factory=None):
    """Create the Store, choosing Postgres vs in-memory.

    Returns a tools.Store with .database_mode == 'postgres' | 'memory'.
    Never raises for a bad/unreachable DATABASE_URL: warns and falls back.
    """
    from .tools import Store  # deferred to avoid a circular import

    if database_url is None:
        database_url = os.environ.get("DATABASE_URL") or None
    if not database_url:
        return Store()

    try:
        backend = PostgresBackend(database_url, connect_factory=connect_factory)
        backend.init_schema()
        tickets, traces = backend.load_all()
    except Exception as exc:
        # Deliberately no URL/credentials in the log line.
        logger.warning(
            "DATABASE_URL is set but Postgres could not be reached at "
            "startup (%s). Falling back to in-memory storage; tickets "
            "and traces will not persist across restarts. Check the "
            "DATABASE_URL value and restart.",
            type(exc).__name__,
        )
        return Store()

    logger.info("Postgres persistence enabled via DATABASE_URL "
                "(%d tickets, %d traces loaded).", len(tickets), len(traces))
    return Store(backend=backend, tickets=tickets, traces=traces)
