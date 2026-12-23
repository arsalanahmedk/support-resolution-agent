import pytest
from fastapi.testclient import TestClient

from app.agent import SupportAgent
from app.knowledge import KnowledgeBase
from app.main import app
from app.tools import Store, lookup_order


@pytest.fixture()
def agent():
    return SupportAgent(KnowledgeBase(), Store())


def test_knowledge_base_has_articles():
    kb = KnowledgeBase()
    titles = {c["title"] for c in kb.chunks}
    assert len(titles) >= 15


def test_retrieval_finds_relevant_article():
    kb = KnowledgeBase()
    hits = kb.search("how long do refunds take to reach my bank")
    assert hits and hits[0]["title"] == "Refund Timeline"


def test_answerable_question_resolved_with_citation(agent):
    r = agent.run("How long does standard delivery take?")
    assert not r["escalated"]
    assert r["citations"]
    assert "3 to 5" in r["answer"]


def test_order_lookup_tool(agent):
    r = agent.run("Where is my order ORD-1001?")
    assert not r["escalated"]
    assert "Wireless Headphones Pro" in r["answer"]
    assert r["trace"]["tool_calls"][0]["tool"] == "lookup_order"


def test_unknown_order_escalates(agent):
    r = agent.run("Where is my order ORD-9999?")
    assert r["escalated"] and r["ticket_id"]


def test_refund_never_auto_approved(agent):
    r = agent.run("I want a refund for ORD-1002")
    assert r["escalated"]
    ticket = agent.store.get_ticket(r["ticket_id"])
    assert ticket["refund"]["status"] == "pending"
    assert ticket["refund"]["amount"] == 89.50


def test_angry_customer_escalates(agent):
    r = agent.run("This is the worst service ever, I am furious")
    assert r["escalated"]
    assert "angry_customer" in r["trace"]["escalation_reasons"]


def test_out_of_scope_escalates(agent):
    r = agent.run("What is the weather in London today?")
    assert r["escalated"]


def test_trace_is_stored(agent):
    agent.run("Which payment methods do you accept?")
    assert len(agent.store.traces) == 1
    trace = agent.store.traces[0]
    assert trace["nodes"][0] == "classify"
    assert trace["estimated_cost_usd"] == 0.0


def test_lookup_order_case_insensitive():
    assert lookup_order("ord-1001")["status"] == "shipped"
    assert lookup_order("ORD-0000") is None


def test_api_chat_and_refund_approval():
    client = TestClient(app)
    assert client.get("/api/health").json()["status"] == "ok"
    r = client.post("/api/chat", json={"message": "I want a refund for ORD-1004"}).json()
    assert r["escalated"] and r["ticket_id"]
    approved = client.post(f"/api/tickets/{r['ticket_id']}/refund/approve").json()
    assert approved["refund"]["status"] == "approved"
    assert approved["status"] == "resolved"
