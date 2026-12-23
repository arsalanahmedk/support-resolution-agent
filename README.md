# Support Resolution Agent

An agentic AI customer-support system for a fictional online store ("Northwind"):
cited answers from a help-centre knowledge base, real tool calls (order lookup,
ticket creation, refund requests), a human escalation queue where **money is
never auto-approved**, and a full trace on every conversation.

Built by Arsalan Ahmed Khan as a portfolio project for AI / Agent Engineer roles.
Customer support is the #1 agentic-AI use case in production (LangChain State
of Agent Engineering 2026), and this project implements the pattern buyers ask
for: narrow scope, grounded citations, human handoff, evals, observability.

## Architecture

```mermaid
flowchart LR
    U[Customer message] --> C[classify intent]
    C --> R[retrieve cited knowledge<br/>TF-IDF over 18 articles]
    R --> T[decide tools<br/>order lookup]
    T --> D[draft answer<br/>extractive local / Gemini if key set]
    D --> G{confidence gate}
    G -->|confident| A[respond with citations]
    G -->|refund / angry / unknown / low confidence| E[escalate to human queue]
    E --> H[human approves refund<br/>or resolves ticket]
    A --> TR[(trace store)]
    E --> TR
```

The workflow is an explicit state graph — each node is a function over a shared
state dict, mirroring a LangGraph `StateGraph` structure without the heavy
dependency. It is **not** LangGraph; the graph is implemented directly in
`app/agent.py` and every node visit is recorded in the trace.

## What it does

- **Knowledge base** — 18 help-centre articles (shipping, returns, refunds,
  warranty, account, billing) as markdown in `knowledge/`, chunked and indexed
  with TF-IDF. Answers cite article titles; the UI shows citation chips.
- **Tools** — `lookup_order` over 5 seeded orders, ticket creation, refund
  requests (always `pending` until a human approves), escalation.
- **Escalation rules** — refund request, angry customer, unknown order, or
  low retrieval confidence → human queue with the full trace attached.
- **Observability** — every conversation stores nodes visited, tool calls,
  citations, confidence, latency (ms) and estimated cost ($0 in local mode).
- **UI** — single-page product UI served by FastAPI: customer chat, live agent
  trace panel (workflow nodes, confidence bar, latency, cost), a human
  escalation-queue dashboard with approve/reject refund actions, and a
  Settings panel (below). Mode (Local/Gemini) and database (memory/postgres)
  badges are always visible in the header. Responsive.
- **Persistence (optional)** — with `DATABASE_URL` set, tickets/escalation
  queue, conversation traces and refund requests persist in Postgres
  (e.g. free Neon) as JSONB documents; without it, everything is in-memory
  and the demo runs with zero setup.

## Measured eval results

`eval.py` runs 30 labelled questions (15 answerable, 4 tool-needed,
7 must-escalate, 4 out-of-scope) in local mode. Measured 23 Dec 2026:

| Metric | Result |
|---|---|
| Resolution rate (answerable + tool) | **100%** (19/19) |
| Groundedness (citation present on resolved) | **94.7%** (18/19) |
| Escalation precision | **100%** |
| Escalation recall | **100%** |
| Avg latency | **1.05 ms** |
| Cost per answer | **$0** (local extractive) |

Honest note: the confidence threshold and the refund-policy-question rule were
tuned against this same eval set after a first run scored 84.2% resolution /
78.6% escalation precision — so treat these as a regression suite, not a
held-out benchmark. Raw output: `eval_results.json`.

## Run it

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app.main:app --port 8000
# open http://localhost:8000
```

Tests and eval:

```bash
.venv/bin/pip install pytest
.venv/bin/python -m pytest tests -q   # 25 tests
.venv/bin/python eval.py
```

## Settings — bring your own Gemini key

The Settings panel in the UI lets you paste **your own** Gemini API key
(password field), with **Save**, **Test key** (one tiny `generateContent`
call that reports ok/fail honestly) and **Clear** buttons.

- With a key set, the agent uses Gemini to draft answers grounded in the
  retrieved citations. Citations, escalation rules and
  refund-never-auto-approved are unchanged. If Gemini errors, the agent
  falls back to the local extractive answer and notes the fallback in
  the trace.
- With no key, it runs in local mode exactly as before ($0, extractive).
- **Security:** a key saved in Settings is held in **server memory only**
  for the session — never written to disk or the database, never logged,
  and the API only ever returns a masked form (`••••last4`). It is lost
  when the server restarts. On a public demo anyone could change these
  settings, so **self-host for real use** and never share your key.
- Endpoints: `GET /api/settings` (mode `local|gemini`, `key_masked`,
  database `memory|postgres`), `POST /api/settings/gemini-key`,
  `DELETE /api/settings/gemini-key`, `POST /api/settings/test-key`.

For a durable server-side key instead, set the environment variable:

```bash
GEMINI_API_KEY=your-key .venv/bin/uvicorn app.main:app --port 8000
```

(A session key saved in Settings takes precedence; clearing it falls
back to the environment key if one is set.)

## Persistence — free Neon Postgres (optional)

Without `DATABASE_URL` the store is in-memory and resets on restart —
fine for the demo. To persist tickets, traces and refund requests:

1. Go to [neon.tech](https://neon.tech) and sign up (free tier).
2. Create a project (any name/region).
3. Copy the connection string Neon shows you
   (`postgresql://user:password@host/dbname?sslmode=require`).
4. On Render: open your service → **Environment** → add
   `DATABASE_URL` with that connection string as the value.
5. Redeploy (or restart) the service.

On startup the app auto-creates three tables if they don't exist
(`support_tickets`, `support_traces`, `support_refund_requests` — each
`id` + JSONB `payload` + `updated_at`) and reloads previous tickets and
traces. Both `postgres://` and `postgresql://` connection strings work.
If `DATABASE_URL` is set but the connection fails at startup, the app
logs a clear warning (without the URL/credentials) and **falls back to
in-memory instead of crashing** — check the value and restart.

> Honest note: the Postgres path is unit-tested with a fake connection
> (schema creation, upserts, serialisation round-trip, fallback) but has
> **not been tested against a live Neon database** — no live Neon was
> available when it was written. Verify on first deploy by creating a
> ticket, restarting, and checking it is still in the queue.

### Render environment variables

| Variable | Required? | Effect |
|---|---|---|
| `DATABASE_URL` | Optional | Neon/Postgres connection string → persistent state. Unset → in-memory. |
| `GEMINI_API_KEY` | Optional | Server-side Gemini key → Gemini drafting for everyone. Unset → local mode; users can still add their own key in Settings (memory-only). |

`render.yaml` declares both as `sync: false` so Render prompts for them;
neither value is ever committed to the repo.

## What this demonstrates

- Agent workflow design (classify → retrieve → tools → draft → gate → respond/escalate)
- RAG with citations and a groundedness metric, not just a chatbot demo
- Safe tool use: refunds require human approval by construction
- Human-in-the-loop escalation with traces a support lead can audit
- Eval harness with resolution / groundedness / escalation precision-recall
- FastAPI backend + polished product UI, zero-cost local mode

## Honest limitations

- Fictional store, seeded orders. In-memory by default (resets on restart);
  Postgres persistence is optional via `DATABASE_URL` and, as noted above,
  untested against a live Neon database.
- Local mode is extractive TF-IDF, not an LLM. Gemini drafting (Settings key
  or `GEMINI_API_KEY`) is implemented with mocked-HTTP unit tests and an
  honest local fallback, but has not been run against the live Gemini API
  with a real key. Intent/anger detection is keyword-based.
- Settings has no auth: on a public deployment anyone could save/clear a
  session key. That is acceptable for a demo (the key is memory-only and
  never returned), but self-host for real use.
- Eval set is small (30) and was used for tuning; a production system needs a
  held-out set, real tickets, and auth.
