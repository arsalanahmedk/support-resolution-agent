"""Tests for Settings (memory-only Gemini key) and Postgres persistence
fallback/serialisation. No live Neon and no real API key are used:
HTTP and the DB connection are faked/mocked."""
import json
import logging

import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.agent import SupportAgent
from app.gemini import GeminiError, generate_text
from app.gemini import test_key as gemini_test_key
from app.knowledge import KnowledgeBase
from app.persistence import (
    PostgresBackend,
    build_store,
    normalize_database_url,
    payload_from_json,
    payload_to_json,
)
from app.settings import RuntimeSettings, mask_key
from app.tools import Store

FAKE_KEY = "fake-test-key-1234567890abcd"


@pytest.fixture()
def client():
    """TestClient with settings reset to a known local/no-env state."""
    saved_env_key = main.settings._env_key
    main.settings._env_key = None
    main.settings.clear_session_key()
    yield TestClient(main.app)
    main.settings.clear_session_key()
    main.settings._env_key = saved_env_key


# ---- masking ---------------------------------------------------------------
def test_mask_key_never_reveals_full_key():
    assert mask_key(FAKE_KEY) == "••••abcd"
    assert FAKE_KEY not in mask_key(FAKE_KEY)
    assert mask_key("short") == "••••••••"  # reveals nothing
    assert mask_key("") is None
    assert mask_key(None) is None


# ---- settings API: mode switching + masking --------------------------------
def test_settings_local_to_gemini_to_local(client):
    r = client.get("/api/settings")
    assert r.status_code == 200
    body = r.json()
    assert body["mode"] == "local"
    assert body["key_masked"] is None
    assert body["database"] in ("memory", "postgres")

    r = client.post("/api/settings/gemini-key", json={"api_key": FAKE_KEY})
    assert r.status_code == 200
    body = r.json()
    assert body["mode"] == "gemini"
    assert body["key_masked"] == "••••abcd"
    assert body["key_source"] == "session"
    assert FAKE_KEY not in r.text  # full key is never returned

    r = client.get("/api/settings")
    assert r.json()["mode"] == "gemini"
    assert FAKE_KEY not in r.text

    r = client.delete("/api/settings/gemini-key")
    assert r.status_code == 200
    assert r.json()["mode"] == "local"
    assert r.json()["key_masked"] is None


def test_settings_rejects_empty_key_without_echo(client):
    r = client.post("/api/settings/gemini-key", json={"api_key": "   "})
    assert r.status_code == 422
    r = client.post("/api/settings/gemini-key", json={})
    assert r.status_code == 422


def test_env_key_used_and_clear_falls_back_to_env():
    s = RuntimeSettings(env_key="env-key-9999wxyz")
    assert s.mode == "gemini" and s.key_source == "env"
    s.set_session_key(FAKE_KEY)
    assert s.key_source == "session"
    s.clear_session_key()
    assert s.mode == "gemini" and s.key_source == "env"  # env takes over
    assert s.public_dict("memory")["key_masked"] == "••••wxyz"


# ---- test-key endpoint (mocked HTTP) ---------------------------------------
def test_test_key_no_key_set(client):
    r = client.post("/api/settings/test-key")
    assert r.status_code == 200
    assert r.json()["ok"] is False
    assert "No Gemini API key" in r.json()["detail"]


def test_test_key_mocked_success_and_failure(client, monkeypatch):
    client.post("/api/settings/gemini-key", json={"api_key": FAKE_KEY})

    seen = {}

    def fake_ok(key):
        seen["key"] = key
        return True, "Key works — Gemini responded successfully."

    monkeypatch.setattr(main, "test_gemini_key", fake_ok)
    r = client.post("/api/settings/test-key")
    assert r.json()["ok"] is True
    assert seen["key"] == FAKE_KEY       # server used the stored key
    assert FAKE_KEY not in r.text        # but never returns it

    monkeypatch.setattr(main, "test_gemini_key",
                        lambda key: (False, "Key test failed: Gemini returned HTTP 400."))
    r = client.post("/api/settings/test-key")
    assert r.json()["ok"] is False
    assert FAKE_KEY not in r.text


def test_gemini_client_mocked_http():
    class FakeResp:
        status_code = 200

        def json(self):
            return {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}

    calls = {}

    def fake_post(url, json=None, headers=None, timeout=None):
        calls.update(url=url, headers=headers)
        return FakeResp()

    assert generate_text(FAKE_KEY, "hi", http_post=fake_post) == "ok"
    assert calls["headers"]["x-goog-api-key"] == FAKE_KEY

    class BadResp:
        status_code = 400

        def json(self):
            return {"error": {"message": "bad key " + FAKE_KEY}}

    with pytest.raises(GeminiError) as exc:
        generate_text(FAKE_KEY, "hi", http_post=lambda *a, **k: BadResp())
    assert FAKE_KEY not in str(exc.value)  # errors never echo key/body

    ok, detail = gemini_test_key(None)
    assert ok is False and "No Gemini API key" in detail


# ---- agent: Gemini drafting + honest fallback ------------------------------
def test_agent_gemini_success_keeps_citations_and_refund_rule():
    settings = RuntimeSettings(env_key=None)
    settings.set_session_key(FAKE_KEY)
    agent = SupportAgent(KnowledgeBase(), Store(), settings=settings,
                         gemini_generate=lambda key, prompt: "Polite grounded answer.")
    r = agent.run("How long does standard delivery take?")
    assert r["answer"] == "Polite grounded answer."
    assert r["citations"] and r["trace"]["mode"] == "gemini"
    assert r["trace"]["gemini_fallback"] is False
    assert FAKE_KEY not in json.dumps(r)

    r = agent.run("I want a refund for ORD-1002")
    assert r["escalated"]  # escalation rules unchanged in Gemini mode
    ticket = agent.store.get_ticket(r["ticket_id"])
    assert ticket["refund"]["status"] == "pending"  # never auto-approved


def test_agent_gemini_failure_falls_back_to_local():
    settings = RuntimeSettings(env_key=None)
    settings.set_session_key(FAKE_KEY)

    def boom(key, prompt):
        raise GeminiError("Gemini returned HTTP 500")

    agent = SupportAgent(KnowledgeBase(), Store(), settings=settings,
                         gemini_generate=boom)
    r = agent.run("How long does standard delivery take?")
    assert "3 to 5" in r["answer"]            # local extractive answer
    assert r["trace"]["mode"] == "local"
    assert r["trace"]["gemini_fallback"] is True  # fallback noted in trace
    assert FAKE_KEY not in json.dumps(r)


# ---- persistence: fallback + serialisation ---------------------------------
def test_database_url_unset_is_in_memory(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    store = build_store()  # reads env: unset
    assert store.database_mode == "memory"
    assert store.backend is None
    assert build_store("").database_mode == "memory"


def test_database_url_bad_connection_falls_back_without_leaking(caplog):
    secret_url = "postgresql://user:s3cr3t-password@nonexistent-host/db"

    def failing_connect(url):
        raise ConnectionError("could not connect")

    with caplog.at_level(logging.WARNING, logger="app.persistence"):
        store = build_store(secret_url, connect_factory=failing_connect)
    assert store.database_mode == "memory"  # fell back, did not crash
    assert "Falling back to in-memory" in caplog.text
    assert "s3cr3t-password" not in caplog.text  # URL/credentials never logged
    assert secret_url not in caplog.text


def test_normalize_database_url_scheme():
    assert normalize_database_url("postgres://u:p@host/db") == \
        "postgresql://u:p@host/db"
    assert normalize_database_url("postgresql://u:p@host/db") == \
        "postgresql://u:p@host/db"


def test_payload_serialisation_round_trip():
    ticket = {
        "id": "TKT-0001", "kind": "refund", "status": "open",
        "customer_message": "refund please — ünïcode ✓",
        "refund": {"order_id": "ORD-1002", "amount": 89.50, "status": "pending"},
        "trace": {"intent": "refund_request", "confidence": 0.5},
        "created_at": "2026-12-23T00:00:00+00:00",
    }
    assert payload_from_json(payload_to_json(ticket)) == ticket
    # psycopg returns JSONB already decoded as dict — that path too:
    assert payload_from_json(ticket) == ticket


class FakeCursor:
    def __init__(self, conn):
        self.conn = conn

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        self.conn.executed.append((sql, params))
        self.conn.last_sql = sql

    def fetchall(self):
        if "support_tickets" in self.conn.last_sql:
            return [(t,) for t in self.conn.rows.get("tickets", [])]
        if "support_traces" in self.conn.last_sql:
            return [(t,) for t in self.conn.rows.get("traces", [])]
        return []


class FakeConnection:
    """Stands in for a psycopg connection (context manager + cursor)."""

    def __init__(self, rows=None):
        self.executed = []
        self.rows = rows or {}
        self.last_sql = ""
        self.committed = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def cursor(self):
        return FakeCursor(self)

    def commit(self):
        self.committed = True


def test_postgres_backend_with_fake_connection():
    existing_ticket = {"id": "TKT-0007", "kind": "escalation",
                       "status": "open", "refund": None}
    existing_trace = {"id": "TRC-0003", "intent": "general"}
    # JSONB may come back as dict (psycopg) or string — exercise both.
    conn = FakeConnection(rows={
        "tickets": [existing_ticket],
        "traces": [payload_to_json(existing_trace)],
    })
    backend = PostgresBackend("postgres://u:p@host/db",
                              connect_factory=lambda url: conn)
    assert backend._url.startswith("postgresql://")  # scheme normalised

    backend.init_schema()
    creates = [sql for sql, _ in conn.executed if "CREATE TABLE IF NOT EXISTS" in sql]
    assert len(creates) == 3  # tickets, traces, refund requests

    tickets, traces = backend.load_all()
    assert tickets == [existing_ticket]
    assert traces == [existing_trace]

    # Store on top of the backend: ids continue, writes hit the backend.
    store = Store(backend=backend, tickets=tickets, traces=traces)
    assert store.database_mode == "postgres"
    ticket = store.create_ticket(
        kind="refund", summary="refund_request",
        customer_message="refund for ORD-1002", trace={},
        refund={"order_id": "ORD-1002", "amount": 89.50, "status": "pending"})
    assert ticket["id"] == "TKT-0008"  # numbering continued after reload
    upserts = [(sql, params) for sql, params in conn.executed
               if "INSERT INTO" in sql]
    tables = {sql.split("INSERT INTO ")[1].split(" ")[0] for sql, _ in upserts}
    assert tables == {"support_tickets", "support_refund_requests"}
    # The JSONB payload round-trips back to the same ticket.
    ticket_payload = next(p for sql, p in upserts
                          if "support_tickets" in sql)[1]
    assert payload_from_json(ticket_payload) == ticket

    trace = store.add_trace({"intent": "shipping", "nodes": ["classify"]})
    assert trace["id"] == "TRC-0004"
    assert any("support_traces" in sql for sql, _ in conn.executed)
