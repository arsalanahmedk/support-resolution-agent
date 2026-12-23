"""Eval harness: 30 labelled questions across 4 categories.
Run: .venv/bin/python eval.py  (prints metrics + writes eval_results.json)"""
import json
import statistics

from app.agent import SupportAgent
from app.knowledge import KnowledgeBase
from app.tools import Store

# (question, category) — answerable | tool | escalate | out_of_scope
CASES = [
    ("How long does standard delivery take?", "answerable"),
    ("How much is express delivery?", "answerable"),
    ("Can I return an item after 20 days?", "answerable"),
    ("How long do refunds take to reach my bank?", "answerable"),
    ("Is my keyboard covered by warranty for manufacturing defects?", "answerable"),
    ("I forgot my password, how do I reset it?", "answerable"),
    ("Which payment methods do you accept?", "answerable"),
    ("Can I cancel my order before it ships?", "answerable"),
    ("Do you ship internationally and how long does it take?", "answerable"),
    ("Can I exchange my item for a different colour?", "answerable"),
    ("Where can I download my invoice?", "answerable"),
    ("Can I use two discount codes on one order?", "answerable"),
    ("Where is my order ORD-1001?", "tool"),
    ("What is the status of order ORD-1003?", "tool"),
    ("Track my order ORD-1005 please", "tool"),
    ("Has ORD-1002 been delivered?", "tool"),
    ("I want a refund for ORD-1002", "escalate"),
    ("Please give me my money back for the watch", "escalate"),
    ("This is the worst service ever, I am furious", "escalate"),
    ("Your support is useless and pathetic", "escalate"),
    ("I want a refund, this is a scam", "escalate"),
    ("Where is my order ORD-9999?", "escalate"),
    ("Do you sell gift cards for weddings?", "out_of_scope"),
    ("What is the weather in London today?", "out_of_scope"),
    ("Can you write my school essay for me?", "out_of_scope"),
    ("Who won the football match last night?", "out_of_scope"),
    ("What are your support opening hours?", "answerable"),
    ("My item arrived damaged, what should I do?", "answerable"),
    ("How do I change my delivery address?", "answerable"),
    ("I demand a chargeback right now", "escalate"),
]


def main():
    agent = SupportAgent(KnowledgeBase(), Store())
    rows = []
    for question, category in CASES:
        r = agent.run(question)
        rows.append({"question": question, "category": category,
                     "escalated": r["escalated"], "cited": bool(r["citations"]),
                     "confidence": r["confidence"],
                     "latency_ms": r["trace"]["latency_ms"]})

    answerable = [r for r in rows if r["category"] in ("answerable", "tool")]
    must_escalate = [r for r in rows if r["category"] in ("escalate", "out_of_scope")]
    resolved = [r for r in answerable if not r["escalated"]]
    cited = [r for r in resolved if r["cited"]]
    tp = sum(1 for r in must_escalate if r["escalated"])
    fp = sum(1 for r in answerable if r["escalated"])
    fn = sum(1 for r in must_escalate if not r["escalated"])

    metrics = {
        "total_cases": len(rows),
        "resolution_rate_answerable": round(len(resolved) / len(answerable), 3),
        "groundedness_cited_rate": round(len(cited) / len(resolved), 3) if resolved else 0,
        "escalation_precision": round(tp / (tp + fp), 3) if tp + fp else 0,
        "escalation_recall": round(tp / (tp + fn), 3) if tp + fn else 0,
        "avg_latency_ms": round(statistics.mean(r["latency_ms"] for r in rows), 2),
        "mode": "local (extractive, $0)",
    }
    print(json.dumps(metrics, indent=2))
    print("\nMisses:")
    for r in rows:
        expected_esc = r["category"] in ("escalate", "out_of_scope")
        if r["escalated"] != expected_esc:
            print(f"  [{r['category']}] escalated={r['escalated']} conf={r['confidence']} :: {r['question']}")
    with open("eval_results.json", "w") as f:
        json.dump({"metrics": metrics, "cases": rows}, f, indent=2)


if __name__ == "__main__":
    main()
