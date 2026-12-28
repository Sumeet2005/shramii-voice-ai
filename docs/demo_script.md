# Shramii Voice AI — Three-Minute Live Demo Script

**Total Target Duration:** `03:00` (180 seconds)\
**Pre-Demo Setup (No Database Reset or Reseed Required):**
1. Ensure Docker PostgreSQL & MongoDB are running (`docker compose up -d`).
2. Launch Streamlit cleanly: `.\.venv\Scripts\streamlit.exe run app.py --server.port 8501`.
3. Open `http://localhost:8501` at `1536×864` or `1366×768` (expanded sidebar).
4. On **Overview** and **Technician Schedule**, select `2026-12-28` (the seeded demonstration service date) if today's date has moved past `2026-12-27`.

---

## Segment 1 — Operations Overview (`00:00 – 00:25`, 25 sec)

- **Page Shown:** **Overview** (`Workspace → Overview`, service date `2026-12-28`)
- **Requirements Demonstrated:** Real-time PostgreSQL + MongoDB operational KPIs, honest infrastructure status badges, zero hardcoded metrics.
- **Presenter Script:**
  > "Welcome to Shramii Voice AI — an AI-powered appliance repair confirmation and technician scheduling platform built with Python, Streamlit, LangChain, LangGraph, Groq, PostgreSQL, MongoDB, and ChromaDB. On the Overview console, every KPI and chart is queried live from PostgreSQL and MongoDB: 10 appointments across 3 active technicians, booked versus open slots, 4 waiting-list customers, and pending human escalations. Notice the sidebar reports live database checks as *Connection Verified* and API credentials honestly as *Configured*."
- **Expected Visible Outcome:** 8 KPI cards, 4 dark-glass Altair charts with full axis labels, and live connectivity badges in the compact top-branded sidebar.

---

## Segment 2 — Call Simulator, IVR Keypad & Detail Extraction (`00:25 – 01:05`, 40 sec)

- **Page Shown:** **Call Simulator** (`AI Operations → Call Simulator`)
- **Requirements Demonstrated:** Text/IVR call simulation (explicitly non-PSTN), Calling Agent deterministic keypad handling, Detail Agent multilingual structured extraction (`json_schema`), PostgreSQL + MongoDB persistence.
- **Action Sequence:**
  1. Select a `Pending Confirmation` appointment (masked phone visible) and click **Start Simulated Call**.
  2. Click **`7 · Invalid Key`** once → show status stays unchanged and menu repeats.
  3. Click **`1 · Confirm`** → show one concise Calling Agent confirmation acknowledgment + one Detail Agent appliance-problem prompt (no duplicate prompts).
  4. Type a natural-language customer reply (English or Hindi, e.g., `"My washing machine is leaking water near Indiranagar Metro, tomorrow at 10 AM"`), note the `Typed Text` vs. `Speech Transcript (Text Input)` selector, and click **Send Message**.
- **Presenter Script:**
  > "In the Call Simulator, we simulate outbound IVR confirmation calls and pasted speech transcripts—no fake microphone or PSTN claims. Pressing 7 logs an invalid key in PostgreSQL without altering the booking. Pressing 1 confirms the visit deterministically and hands off to the Detail Agent, which uses Groq structured JSON Schema output to extract the appliance problem, landmark, and preferred time in English, Hindi, or Hinglish—updating both PostgreSQL and MongoDB while displaying live telemetry on the right."
- **Expected Visible Outcome:** Chronological chat transcript without duplicates, live `Executed Agents Pipeline` (`dispatcher → calling_agent → detail_agent → decision_agent → end_node`), structured `Extracted Visit Details` card, and `Confirmed` status badge.

---

## Segment 3 — Grounded Multilingual RAG (Supported vs. Unsupported) (`01:05 – 01:35`, 30 sec)

- **Page Shown:** **Knowledge Base** (`AI Operations → Knowledge Base`)
- **Requirements Demonstrated:** ChromaDB persistent vector store (`29` chunks), local multilingual embeddings (`paraphrase-multilingual-MiniLM-L12-v2`), calibrated `0.42` threshold, anti-hallucination guardrail, fictional demo-pricing transparency.
- **Action Sequence:**
  1. Run query: `"How much does washing machine drainage repair cost?"` (`en`) → show `Supported` (`~0.56 >= 0.42`), green threshold bar, grounded demo INR estimate (`₹499–₹899`), and cited `price_list.md` chunks.
  2. Run query: `"How much does a refrigerator compressor replacement cost?"` (`en`) → show `Unsupported (Escalates)` (`~0.37 < 0.42`), zero invented price, and automatic specialist handoff.
- **Presenter Script:**
  > "Our Knowledge Base runs local multilingual MiniLM embeddings over ChromaDB with a calibrated 0.42 cosine threshold. Supported questions return grounded answers citing the exact demo price-list chunk. Unsupported questions like refrigerator compressor replacement fall below threshold, never hallucinate a price, and escalate cleanly to Human Review."
- **Expected Visible Outcome:** Supported score bar + cited chunks on query 1; rejected below-threshold assessment + no fabricated quote on query 2.

---

## Segment 4 — Technician Schedule & Deterministic Scheduling (`01:35 – 01:55`, 20 sec)

- **Page Shown:** **Technician Schedule** (`Workspace → Technician Schedule`, date `2026-12-28`)
- **Requirements Demonstrated:** PostgreSQL-backed technician dispatch board, GiST overlap exclusion & `UNIQUE(slot_id)` double-booking guards, open slots ready for rescheduling and priority waiting-list promotion.
- **Presenter Script:**
  > "On Technician Schedule, every slot ID, utilization bar, booked appointment, and open dispatch window comes directly from PostgreSQL. All reservations, reschedules, cancellations, and waiting-list promotions run through `services/scheduler.py` with `SELECT ... FOR UPDATE` row locks, a `UNIQUE(slot_id)` constraint, and a PostgreSQL GiST exclusion constraint preventing overlapping technician windows."
- **Expected Visible Outcome:** 3 technician groups with utilization bars and color-coded booked vs. open chronological slot cards.

---

## Segment 5 — Human Review & HITL Interrupt/Resume (`01:55 – 02:25`, 30 sec)

- **Page Shown:** **Human Review** (`Supervision → Human Review`)
- **Requirements Demonstrated:** LangGraph `interrupt()` / `Command(resume=...)`, prominent appliance + original customer question context, mandatory explicit reviewer notes, cross-DB MongoDB/PostgreSQL consistency, and Resolved History preservation.
- **Action Sequence:**
  1. Show **Pending Review** separating **Resumable LangGraph HITL Threads** from **Manual-Review-Only Cases**, highlighting the **Case Appliance** and **Original Customer Question** displayed inside the resolution form with a required blank **Reviewer Notes** field.
  2. Switch briefly to **Resolved History** to show preserved historical audit cards.
- **Presenter Script:**
  > "When an urgent safety hazard like a burning smell or an unsupported pricing question occurs, LangGraph pauses the exact thread via `interrupt()` and creates a single deduplicated escalation in MongoDB. Here in Human Review, supervisors see the customer's exact appliance and question alongside a mandatory reviewer-note form, then resume the paused LangGraph thread via `Command(resume=...)` while keeping full audit history intact."
- **Expected Visible Outcome:** Pending HITL thread cards with appliance/question context, empty required reviewer-note input, and green-accented Resolved History cards.

---

## Segment 6 — Agent Workflow & Observability / LangSmith (`02:25 – 03:00`, 35 sec)

- **Pages Shown:** **Agent Workflow** (`AI Operations → Agent Workflow`) → **Observability** (`Supervision → Observability`)
- **Requirements Demonstrated:** Compiled 7-node LangGraph topology (`docs/agent_workflow.mmd`), `PostgresSaver` checkpoint inspection, MongoDB collections (`call_transcripts`, `extracted_details`, `agent_decision_logs`), and LangSmith tracing.
- **Action Sequence:**
  1. Show the compiled dark-mode Mermaid workflow graph and select a recent persisted thread in the **Live Workflow Execution & Checkpoint Inspector** to show its executed agent pipeline and event audit table.
  2. Open **Observability** to show the 5 infrastructure cards (PostgreSQL, MongoDB, ChromaDB `Connection Verified`; Groq & LangSmith `Configured`), exact DB totals, and chronological `LangGraph Checkpoints` / `Decision Logs`.
- **Presenter Script:**
  > "Finally, Agent Workflow renders our compiled 7-node LangGraph topology and lets engineers inspect any persisted `PostgresSaver` checkpoint thread and event trail. Observability surfaces live database health, exact MongoDB transcript, extraction, and decision-log totals, and our LangSmith tracing configuration—with standalone CLI verification scripts (`python -m evaluation.verify_langsmith_live` and `python -m evaluation.verify_groq_live`) plus 196 passing offline automated tests (0 failed, 0 skipped) and Ruff passing cleanly. Thank you!"
- **Expected Visible Outcome:** Crisp dark-mode Mermaid diagram, checkpoint execution timeline, 5 infrastructure cards, and tabbed MongoDB/checkpoint tables.
