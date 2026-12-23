"""Agent tools + store. Refunds NEVER auto-approve: they create a
pending request that a human must approve in the escalation queue.

The store is in-memory by default. If a persistence backend is passed
(see app/persistence.py, enabled via DATABASE_URL), tickets, traces and
refund requests are also written to Postgres and reloaded on startup.
The Gemini API key is never stored here or in the database.
"""
import itertools
import logging
import threading
from datetime import datetime, timezone

logger = logging.getLogger(__name__)

ORDERS = {
    "ORD-1001": {"id": "ORD-1001", "customer": "Ayesha Khan", "item": "Wireless Headphones Pro",
                 "status": "shipped", "eta": "2 business days", "total": 129.99, "carrier": "DHL"},
    "ORD-1002": {"id": "ORD-1002", "customer": "Bilal Ahmed", "item": "Mechanical Keyboard K87",
                 "status": "delivered", "eta": "delivered 3 days ago", "total": 89.50, "carrier": "FedEx"},
    "ORD-1003": {"id": "ORD-1003", "customer": "Sara Malik", "item": "Smart Watch Series 5",
                 "status": "processing", "eta": "ships today", "total": 249.00, "carrier": "UPS"},
    "ORD-1004": {"id": "ORD-1004", "customer": "Usman Tariq", "item": "USB-C Docking Station",
                 "status": "delivered", "eta": "delivered 20 days ago", "total": 74.99, "carrier": "DHL"},
    "ORD-1005": {"id": "ORD-1005", "customer": "Fatima Noor", "item": "Noise-Cancelling Earbuds",
                 "status": "shipped", "eta": "tomorrow", "total": 59.99, "carrier": "FedEx"},
}


def _next_counter(items, prefix):
    """Continue id numbering after the highest loaded id (TKT-0007 -> 8)."""
    highest = 0
    for item in items:
        item_id = str(item.get("id", ""))
        if item_id.startswith(prefix):
            try:
                highest = max(highest, int(item_id[len(prefix):]))
            except ValueError:
                pass
    return itertools.count(highest + 1)


class Store:
    """Thread-safe store for tickets, refunds, traces.

    backend=None  -> pure in-memory (default, zero setup).
    backend set   -> every write is also persisted via the backend
                     (app.persistence.PostgresBackend).
    """

    def __init__(self, backend=None, tickets=None, traces=None):
        self.lock = threading.Lock()
        self.backend = backend
        self.database_mode = "postgres" if backend is not None else "memory"
        self.tickets = list(tickets or [])
        self.traces = list(traces or [])
        self._ticket_ids = _next_counter(self.tickets, "TKT-")
        self._trace_ids = _next_counter(self.traces, "TRC-")

    # ---- persistence helpers (best-effort, never crash the request) ----
    def _persist_ticket(self, ticket):
        if self.backend is None:
            return
        try:
            self.backend.save_ticket(ticket)
        except Exception as exc:  # DB hiccup mid-run: keep serving
            logger.warning("Could not persist ticket %s (%s); kept in memory.",
                           ticket.get("id"), type(exc).__name__)

    def _persist_trace(self, trace):
        if self.backend is None:
            return
        try:
            self.backend.save_trace(trace)
        except Exception as exc:
            logger.warning("Could not persist trace %s (%s); kept in memory.",
                           trace.get("id"), type(exc).__name__)

    def create_ticket(self, kind, summary, customer_message, trace, refund=None):
        with self.lock:
            ticket = {
                "id": f"TKT-{next(self._ticket_ids):04d}",
                "kind": kind, "summary": summary,
                "customer_message": customer_message,
                "status": "open",
                "refund": refund,  # {order_id, amount, status: pending|approved|rejected}
                "trace": trace,
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            self.tickets.append(ticket)
            self._persist_ticket(ticket)
            return ticket

    def save_ticket(self, ticket):
        """Persist a ticket after an in-place update (approve/resolve)."""
        with self.lock:
            self._persist_ticket(ticket)
            return ticket

    def add_trace(self, trace):
        with self.lock:
            trace["id"] = f"TRC-{next(self._trace_ids):04d}"
            self.traces.append(trace)
            self._persist_trace(trace)
            return trace

    def get_ticket(self, ticket_id):
        return next((t for t in self.tickets if t["id"] == ticket_id), None)


def lookup_order(order_id: str):
    return ORDERS.get(order_id.upper())
