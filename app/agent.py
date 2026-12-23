"""Support Resolution Agent — explicit state-graph workflow.

Nodes: classify -> retrieve -> decide_tools -> draft -> confidence_gate
       -> respond | escalate

Implemented as an explicit graph (not LangGraph) so it runs with zero
heavy dependencies; the node/edge structure mirrors a LangGraph StateGraph
and each node is a pure function over the shared state dict.

Local mode (default): extractive cited answers from TF-IDF retrieval,
estimated cost $0. If a Gemini API key is available — from the
GEMINI_API_KEY environment variable or saved in the Settings UI (held in
server memory only, never persisted or logged) — the draft node asks
Gemini to draft the answer grounded in the retrieved citations. Citations,
escalation rules and refund-never-auto-approved are unchanged either way.
On any Gemini error the local extractive draft is used and the fallback
is noted in the trace.
"""
import re
import time

from . import gemini as gemini_client
from .knowledge import KnowledgeBase
from .settings import RuntimeSettings
from .tools import Store, lookup_order

ANGRY = ["angry", "furious", "terrible", "worst", "useless", "scam", "fraud",
         "never again", "disgusting", "pathetic", "lawsuit", "sue you"]
REFUND_WORDS = ["refund", "money back", "chargeback"]
ORDER_RE = re.compile(r"ORD-\d{4}", re.I)
CONFIDENCE_THRESHOLD = 0.10  # tuned on eval set: out-of-scope queries score 0.0


class SupportAgent:
    def __init__(self, kb: KnowledgeBase, store: Store, settings=None,
                 gemini_generate=None):
        self.kb = kb
        self.store = store
        # settings: RuntimeSettings (env key + in-memory session key).
        # gemini_generate: injectable for tests; defaults to the real client.
        self.settings = settings if settings is not None else RuntimeSettings()
        self._gemini_generate = gemini_generate or gemini_client.generate_text

    @property
    def gemini_key(self):
        return self.settings.effective_key

    @gemini_key.setter
    def gemini_key(self, key):
        if key:
            self.settings.set_session_key(key)
        else:
            self.settings.clear_session_key()

    # ---- nodes -------------------------------------------------------------
    def node_classify(self, s):
        msg = s["message"].lower()
        s["angry"] = any(w in msg for w in ANGRY)
        # "How long do refunds take?" is a policy question, not a refund request.
        informational = any(p in msg for p in
                            ["how long", "how do refunds", "refund policy", "when will"])
        s["wants_refund"] = any(w in msg for w in REFUND_WORDS) and not informational
        m = ORDER_RE.search(s["message"])
        s["order_id"] = m.group(0).upper() if m else None
        if s["wants_refund"]:
            s["intent"] = "refund_request"
        elif s["order_id"] or any(w in msg for w in ["track", "where is my order", "order status", "delivery status"]):
            s["intent"] = "order_status"
        elif any(w in msg for w in ["return", "exchange", "send back"]):
            s["intent"] = "returns"
        elif any(w in msg for w in ["warranty", "broken", "faulty", "defect", "stopped working"]):
            s["intent"] = "warranty"
        elif any(w in msg for w in ["password", "account", "sign in", "login", "log in"]):
            s["intent"] = "account"
        elif any(w in msg for w in ["pay", "billing", "invoice", "discount", "promo", "cancel"]):
            s["intent"] = "billing"
        elif any(w in msg for w in ["ship", "deliver", "arrive", "how long"]):
            s["intent"] = "shipping"
        else:
            s["intent"] = "general"
        s["nodes"].append("classify")
        return s

    def node_retrieve(self, s):
        s["hits"] = self.kb.search(s["message"], top_k=3)
        s["confidence"] = s["hits"][0]["score"] if s["hits"] else 0.0
        s["nodes"].append("retrieve")
        return s

    def node_decide_tools(self, s):
        s["tool_calls"] = []
        if s["intent"] == "order_status" and s["order_id"]:
            order = lookup_order(s["order_id"])
            s["tool_calls"].append({"tool": "lookup_order", "args": {"order_id": s["order_id"]},
                                    "result": order or "not_found"})
            s["order"] = order
        s["nodes"].append("decide_tools")
        return s

    def node_draft(self, s):
        parts, citations = [], []
        if s.get("order"):
            o = s["order"]
            parts.append(f"Your order {o['id']} ({o['item']}) is currently {o['status']} "
                         f"via {o['carrier']} — {o['eta']}.")
        for hit in s["hits"][:2]:
            if hit["score"] >= 0.08:
                parts.append(hit["text"])
                if hit["title"] not in citations:
                    citations.append(hit["title"])
        s["draft"] = " ".join(parts)
        s["citations"] = citations
        s["gemini_fallback"] = False
        if self.gemini_key and s["draft"]:
            try:
                s["draft"] = self._gemini_draft(s["message"], s["draft"], citations)
                s["llm_used"] = True
            except Exception:
                # Honest fallback: keep the local extractive draft and
                # record it in the trace. No key/error detail is stored.
                s["gemini_fallback"] = True
        s["nodes"].append("draft")
        return s

    def node_confidence_gate(self, s):
        reasons = []
        if s["angry"]:
            reasons.append("angry_customer")
        if s["wants_refund"]:
            reasons.append("refund_requires_human_approval")
        if s["intent"] == "order_status" and s["order_id"] and not s.get("order"):
            reasons.append("order_not_found")
        if not s["draft"] or (s["confidence"] < CONFIDENCE_THRESHOLD and not s.get("order")):
            reasons.append("low_confidence_or_unknown_topic")
        s["escalation_reasons"] = reasons
        s["escalate"] = bool(reasons)
        s["nodes"].append("confidence_gate")
        return s

    # ---- terminal nodes ------------------------------------------------------
    def node_respond(self, s):
        s["nodes"].append("respond")
        s["answer"] = s["draft"]
        return s

    def node_escalate(self, s, trace):
        s["nodes"].append("escalate")
        refund = None
        if s["wants_refund"]:
            order = lookup_order(s["order_id"]) if s["order_id"] else None
            refund = {"order_id": s["order_id"],
                      "amount": order["total"] if order else None,
                      "status": "pending"}  # human approves; never auto-approved
        kind = "refund" if s["wants_refund"] else "escalation"
        ticket = self.store.create_ticket(
            kind=kind,
            summary=f"{s['intent']}: {', '.join(s['escalation_reasons'])}",
            customer_message=s["message"], trace=trace, refund=refund)
        s["ticket"] = ticket
        if s["wants_refund"]:
            s["answer"] = ("I've created a refund request for human review — refunds are "
                           "never auto-approved. " + (s["draft"] + " " if s["draft"] else "")
                           + f"Your ticket is {ticket['id']}; our team will confirm by email.")
        else:
            s["answer"] = ("I want to make sure you get the right help, so I've passed this "
                           f"to a human specialist (ticket {ticket['id']}). "
                           + (("Meanwhile: " + s["draft"]) if s["draft"] else
                              "They will reply within 4 working hours."))
        return s

    # ---- graph runner --------------------------------------------------------
    def run(self, message: str):
        start = time.perf_counter()
        s = {"message": message, "nodes": [], "llm_used": False,
             "gemini_fallback": False}
        for node in (self.node_classify, self.node_retrieve,
                     self.node_decide_tools, self.node_draft,
                     self.node_confidence_gate):
            s = node(s)
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        trace = {
            "message": message, "intent": s["intent"], "nodes": list(s["nodes"]),
            "tool_calls": s["tool_calls"], "citations": s["citations"],
            "confidence": s["confidence"], "latency_ms": latency_ms,
            "estimated_cost_usd": 0.0 if not s["llm_used"] else None,
            "mode": "gemini" if s["llm_used"] else "local",
            "gemini_fallback": s.get("gemini_fallback", False),
            "escalated": s["escalate"], "escalation_reasons": s["escalation_reasons"],
        }
        s = self.node_escalate(s, trace) if s["escalate"] else self.node_respond(s)
        trace["nodes"] = s["nodes"]
        trace["answer"] = s["answer"]
        if s.get("ticket"):
            trace["ticket_id"] = s["ticket"]["id"]
        self.store.add_trace(trace)
        return {
            "answer": s["answer"], "intent": s["intent"],
            "citations": s["citations"], "confidence": s["confidence"],
            "escalated": s["escalate"],
            "ticket_id": s["ticket"]["id"] if s.get("ticket") else None,
            "trace": trace,
        }

    def _gemini_draft(self, question, draft, citations):
        """Draft with Gemini, grounded ONLY in the retrieved draft/citations.

        Raises on any failure; the caller falls back to the local draft.
        """
        sources = ", ".join(citations) if citations else "none"
        prompt = (
            "You are a customer-support agent for the fictional store "
            "Northwind. Write a clear, polite answer to the customer using "
            "ONLY the facts in the grounded draft below, which was retrieved "
            f"from these help-centre articles: {sources}. Add no new facts, "
            "prices, dates or promises. Do not mention that you are an AI "
            "model. "
            f"Customer question: {question} Grounded draft: {draft}"
        )
        return self._gemini_generate(self.gemini_key, prompt)
