"""FastAPI app: chat API, escalation queue admin, traces, settings, static UI.

Settings: a user may save their own Gemini API key. It is held in server
memory ONLY (see app/settings.py) — never written to disk/DB, never
logged, and the API only ever returns its masked form.

Persistence: if DATABASE_URL is set, state persists in Postgres
(Neon); otherwise in-memory. See app/persistence.py.
"""
import logging
from pathlib import Path

from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .agent import SupportAgent
from .gemini import test_key as test_gemini_key
from .knowledge import KnowledgeBase
from .persistence import build_store
from .settings import RuntimeSettings

logging.basicConfig(level=logging.INFO)
BASE = Path(__file__).resolve().parent.parent
app = FastAPI(title="Support Resolution Agent")
store = build_store()  # Postgres if DATABASE_URL set, else in-memory
settings = RuntimeSettings()  # GEMINI_API_KEY env + in-memory session key
agent = SupportAgent(KnowledgeBase(), store, settings=settings)


class ChatIn(BaseModel):
    message: str


@app.get("/")
def index():
    return FileResponse(BASE / "static" / "index.html")


@app.get("/api/health")
def health():
    return {"status": "ok", "mode": settings.mode,
            "database": store.database_mode,
            "articles": len({c['title'] for c in agent.kb.chunks}),
            "chunks": len(agent.kb.chunks)}


@app.post("/api/chat")
def chat(payload: ChatIn):
    if not payload.message.strip():
        raise HTTPException(422, "message is empty")
    return agent.run(payload.message.strip())


# ---- settings (Gemini key, memory-only) -----------------------------------
@app.get("/api/settings")
def get_settings():
    """Mode + masked key + database mode. Never returns the full key."""
    return settings.public_dict(store.database_mode)


@app.post("/api/settings/gemini-key")
def save_gemini_key(payload: dict = Body(...)):
    # Parsed manually (not a pydantic model) so validation errors can
    # never echo the submitted key back in an error response.
    key = payload.get("api_key") if isinstance(payload, dict) else None
    if not isinstance(key, str) or not key.strip():
        raise HTTPException(422, "api_key is required")
    settings.set_session_key(key.strip())
    return settings.public_dict(store.database_mode)


@app.delete("/api/settings/gemini-key")
def clear_gemini_key():
    settings.clear_session_key()
    return settings.public_dict(store.database_mode)


@app.post("/api/settings/test-key")
def test_key():
    """One tiny Gemini call with the effective key. Reports ok/fail
    honestly; the key itself is never included in the response."""
    ok, detail = test_gemini_key(settings.effective_key)
    return {"ok": ok, "detail": detail, **settings.public_dict(store.database_mode)}


# ---- escalation queue ------------------------------------------------------
@app.get("/api/tickets")
def tickets():
    return {"tickets": store.tickets}


@app.post("/api/tickets/{ticket_id}/refund/{decision}")
def refund_decision(ticket_id: str, decision: str):
    ticket = store.get_ticket(ticket_id)
    if not ticket or not ticket.get("refund"):
        raise HTTPException(404, "refund ticket not found")
    if decision not in ("approve", "reject"):
        raise HTTPException(422, "decision must be approve or reject")
    ticket["refund"]["status"] = "approved" if decision == "approve" else "rejected"
    ticket["status"] = "resolved"
    store.save_ticket(ticket)  # persist decision if Postgres is enabled
    return ticket


@app.post("/api/tickets/{ticket_id}/resolve")
def resolve_ticket(ticket_id: str):
    ticket = store.get_ticket(ticket_id)
    if not ticket:
        raise HTTPException(404, "ticket not found")
    ticket["status"] = "resolved"
    store.save_ticket(ticket)
    return ticket


@app.get("/api/traces")
def traces():
    return {"traces": store.traces[-50:]}
