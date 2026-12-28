# Shramii Voice AI

An AI-powered appliance repair appointment confirmation, detail collection, grounded Q&A, and deterministic technician scheduling platform built with **Python 3.12**, **Streamlit**, **LangChain**, **LangGraph**, **Groq**, **Pydantic v2**, **PostgreSQL (SQLAlchemy 2.x + PostgresSaver)**, **MongoDB (PyMongo)**, **ChromaDB**, and **LangSmith**.

---

## 1. Project Overview & Problem Statement

Home-appliance repair operations frequently lose technician capacity to unconfirmed appointments, last-minute cancellations, incomplete repair notes (missing symptoms, landmarks, or preferred windows), and double-booked time slots. Meanwhile, customers ask repair-pricing or policy questions in English, Hindi, or Hinglish—and occasionally report urgent electrical safety hazards (burning smells, smoke, sparks) that must never receive automated DIY advice.

**Shramii Voice AI** solves this end-to-end through a coordinated three-agent LangGraph workflow backed by transactional relational scheduling and unstructured audit storage:

- **Automates outbound appointment confirmation calls** via a deterministic text/IVR-keypad and pasted-transcript simulator (`1` Confirm, `2` Cancel, `3` Reschedule, invalid keys, no answer, and natural-language responses).
- **Collects structured appliance details** in English, Hindi, and Hinglish without fabricating missing fields.
- **Answers FAQ and demonstration price questions strictly from a grounded ChromaDB RAG knowledge base**, escalating unsupported questions to human operators rather than hallucinating quotes.
- **Enforces double-booking and overlap prevention at the PostgreSQL engine level** (`UNIQUE`, GiST exclusion constraints, and `SELECT ... FOR UPDATE` row locking) while promoting compatible waiting-list customers when slots open.
- **Pauses safely for Human-in-the-Loop (HITL) review** via LangGraph `interrupt()` / `Command(resume=...)` on urgent safety hazards, unsupported RAG questions, and scheduling conflicts.

> **Important Scope Note (Simulation & Proposed External Integrations):** The current application is a **text-based IVR keypad and pasted speech-transcript simulator** inside Streamlit. It does **not** place real PSTN phone calls, capture live microphone audio, run live ASR, or generate TTS audio. Production telephony adapters (e.g., Twilio or Exotel) and **external booking-platform / CRM integrations** are documented as **proposed future extensions (not implemented)** in [docs/voice_simulation_and_production_telephony.md](docs/voice_simulation_and_production_telephony.md) and [docs/integration_design.md](docs/integration_design.md).

---

## 2. Core Features & The Three Agents

| Agent / Component | Primary Modules | Responsibilities |
| :--- | :--- | :--- |
| **1. Calling Agent** | `agents/calling_agent.py`, `agents/intent_classifier.py`, `agents/schemas/calling.py`, `services/call_service.py` | Deterministic IVR keypad handling (`1` Confirm, `2` Cancel, `3` Reschedule, `7`/invalid keys, `No Answer`), dynamic multilingual intent/safety/DNC/slot classification (`GroqIntentClassifier` with dynamic `Asia/Kolkata` date & weekday injection + conservative `SafeFallbackIntentClassifier` with explicit opt-out and negated-cancellation protection), Do-Not-Call (`do_not_call = True`) enforcement, post-confirmation change-of-mind routing, English/Hindi/Hinglish prompts, PostgreSQL `call_responses` logging, and MongoDB `call_transcripts`. |
| **2. Detail Agent** | `agents/detail_agent.py`, `agents/schemas/detail.py`, `services/detail_service.py` | Multi-turn structured extraction of `appliance_problem`, `service_address`/`address_landmark`, and `preferred_time_text` in English, Hindi, and Hinglish using LangChain + Groq structured output (`method="json_schema", strict=True` where supported). Detects ambiguous time windows (`"after lunch, maybe"`) and critical safety hazards (`burning_smell`, `smoke`, `sparks`, `electric_shock`). |
| **3. Decision Agent** | `agents/decision_agent.py`, `agents/schemas/decision.py`, `services/decision_service.py` | Stateless deterministic business-rule engine coordinating with `services/scheduler.py` for PostgreSQL-locked confirmation, cancellation slot release, priority waiting-list promotion (`pending_confirmation`), atomic rescheduling, status-aware `No Answer` preservation, Do-Not-Call suppression, idempotent MongoDB `agent_decision_logs`, and daily technician schedule generation. |
| **Grounded RAG Subsystem** | `rag/ingestion.py`, `rag/knowledge_base.py`, `rag/embeddings.py`, `rag/retriever.py`, `rag/qa_service.py` | Persistent ChromaDB vector store (`shramii_knowledge_base`) with local multilingual embeddings, calibrated cosine relevance gating (`0.42`), post-generation currency verification, and automatic human handoff on unsupported queries. |
| **8-Page Operations Console** | `app.py`, `ui/styles.py`, `ui/components.py`, `ui/navigation.py`, `ui/data_access.py`, `ui/pages/*` | Dark-theme (*Aurora Glass — Midnight Minimal*) Streamlit operations platform: Overview, Appointments, Technician Schedule, Call Simulator, Agent Workflow, Knowledge Base, Human Review, and Observability. |

---

## 3. Architecture & Technology Stack

- **Runtime & Validation:** Python 3.12, Pydantic v2, `pydantic-settings`
- **Frontend:** Streamlit (multipage `st.navigation`, `AppTest`, Altair charts, Mermaid workflow rendering)
- **AI Orchestration & LLM:** LangChain, LangGraph (`StateGraph`, `PostgresSaver`, `interrupt`, `Command(resume=...)`), `langchain-groq` (`ChatGroq`, default `openai/gpt-oss-120b` via centralized `agents/llm_config.py::build_structured_groq_runnable` using `with_structured_output(schema, method="json_schema", strict=True)` on strict-JSON-Schema-capable models, with `function_calling` fallback for non-strict models)
- **Relational Store:** PostgreSQL 16 (Docker), SQLAlchemy 2.x, `psycopg` + `psycopg_pool`, `btree_gist` exclusion constraints
- **Document Store:** MongoDB 7 (Docker), PyMongo
- **Vector Store & Embeddings:** ChromaDB (`langchain-chroma`, local `.chroma/`) + local `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (`langchain-huggingface`, cached in `.cache/huggingface`)
- **Observability:** LangSmith (`@traceable`, `WorkflowRunner` metadata/tags, standalone `evaluation/verify_langsmith_live.py`)

### System Architecture Diagram

```mermaid
flowchart TD
    UI["Streamlit Operations Console (8 Pages)"] --> DA["UI Data Access Layer (ui/data_access.py)"]
    UI --> WR["LangGraph WorkflowRunner (graph/runner.py)"]

    WR --> DISP["dispatcher"]
    DISP --> CALL["calling_agent (CallService)"]
    DISP --> DET["detail_agent (DetailService)"]
    DISP --> RAG["rag_agent (RAGService)"]
    DISP --> DEC["decision_agent (DecisionService)"]

    CALL --> DET
    CALL --> RAG
    CALL --> DEC
    DET --> DEC
    RAG --> DEC
    DEC --> HITL["human_handoff (LangGraph interrupt / resume)"]
    DEC --> ENDN["end_node"]
    HITL --> ENDN

    DET --> GROQ["Groq API (openai/gpt-oss-120b, Strict JSON Schema)"]
    RAG --> GROQ
    RAG --> CHROMA["ChromaDB (.chroma / multilingual MiniLM-L12-v2)"]

    CALL --> SCHED["Scheduling Engine (services/scheduler.py)"]
    DEC --> SCHED

    SCHED --> PG["PostgreSQL 16 (6 Business Tables + GiST Guard)"]
    WR --> PGCP["PostgreSQL Checkpointer (checkpoints / blobs / writes)"]
    CALL --> MONGO["MongoDB 7 (call_transcripts)"]
    DET --> MONGO2["MongoDB 7 (extracted_details)"]
    DEC --> MONGO3["MongoDB 7 (agent_decision_logs)"]
    HITL --> MONGO3

    WR -. "Optional Tracing" .-> LS["LangSmith (AWS US / US / EU)"]
```

---

## 4. LangGraph Multi-Agent Workflow (`graph/`)

The compiled `StateGraph` ([docs/agent_workflow.mmd](docs/agent_workflow.mmd)) unifies 7 nodes (`dispatcher`, `calling_agent`, `detail_agent`, `rag_agent`, `decision_agent`, `human_handoff`, `end_node`) over a JSON-serializable `ShramiiWorkflowState` (`graph/state.py`):

- **Append-Only Audit Trails:** `event_history` and `agent_execution_history` use `operator.add` reducers so every multi-turn transition is recorded chronologically.
- **Enum-Driven Conditional Routing (`graph/routing.py`):** Routes deterministically using `CallNextAction`, `DetailNextAction`, `DecisionNextAction`, and `DecisionType`.
- **Durable State (`graph/checkpointer.py`):** `PostgresSaver` stores thread snapshots in dedicated PostgreSQL checkpoint tables (`checkpoints`, `checkpoint_blobs`, `checkpoint_writes`, `checkpoint_migrations`), separated from operational tables.
- **Genuine HITL Pause & Resume:** `human_handoff_node` persists an idempotent escalation in MongoDB before calling LangGraph `interrupt(review_payload)`. Operators resolve the case in the **Human Review** page, which validates `HumanResolutionInput` and executes `Command(resume=...)` on the exact paused `thread_id`.

Regenerate the compiled Mermaid diagram at any time:

```powershell
.\.venv\Scripts\python.exe -m graph.runner --export-mermaid
```

---

## 5. Grounded Multilingual RAG & Embeddings (`rag/`)

- **Knowledge Corpus:**
  - `rag/documents/faq.md` — 13 bilingual (English & Hindi) operational FAQs matching actual implemented rules.
  - `rag/documents/price_list.md` — **Fictional demonstration-only mock estimates in INR** (explicitly labeled as demo pricing; technician inspection and spare-part caveats always preserved).
- **Local Multilingual Embeddings (`rag/embeddings.py`):** Uses `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` with `normalize_embeddings=True` cached locally in `.cache/huggingface` so English, Hindi (Devanagari), and Hinglish queries share one semantic vector space without external embedding APIs.
- **Calibrated Confidence Threshold (`rag/retriever.py`):** Converts ChromaDB cosine distance to similarity (`relevance = max(0.0, min(1.0, 1.0 - distance))`) and enforces `DEFAULT_MIN_RELEVANCE_THRESHOLD = 0.42` (`DEFAULT_TOP_K = 4`).
- **Anti-Hallucination & Safety Guardrails (`rag/qa_service.py`):**
  - Critical safety hazards short-circuit before LLM generation and escalate immediately without DIY repair advice.
  - Below-threshold queries (e.g., refrigerator compressor replacement) return `is_supported=False, requires_human=True` and route to Human Review without calling the LLM to guess a price.
  - A post-generation currency guardrail rejects any LLM answer containing an INR/currency figure absent from retrieved chunks.

---

## 6. Why PostgreSQL + MongoDB?

| Dimension | PostgreSQL 16 (Relational / Transactional) | MongoDB 7 (Document / Audit) |
| :--- | :--- | :--- |
| **Role in Shramii** | System of record for operational scheduling & LangGraph checkpoints. | Append-heavy conversational, extraction, and decision audit store. |
| **Tables / Collections** | `customers`, `technicians`, `technician_slots`, `visits`, `waiting_list`, `call_responses` (+ LangGraph `checkpoints`, `checkpoint_blobs`, `checkpoint_writes`, `checkpoint_migrations`). | `call_transcripts`, `extracted_details`, `agent_decision_logs`. |
| **Key Strengths Used** | Strict foreign keys, native enums (`visit_status_enum`), `UNIQUE (slot_id)` double-booking prevention, `btree_gist` exclusion constraint (`excl_technician_slots_no_overlap`) preventing overlapping windows, and atomic `SELECT ... FOR UPDATE` transactions for slot reservation, rescheduling, and waiting-list promotion. | Natural storage for variable-length multi-turn transcripts, nested bilingual LLM extraction payloads (`extracted_json`), flexible `decision_metadata` (RAG citations, safety flags, `dedup_key`, `human_resolution`, `preserved_visit_status`), and fast time-ordered queries via 10 custom indexes. |
| **Failure Isolation** | Always commits authoritative booking/status state first; rolls back atomically on scheduling conflicts. | If MongoDB is temporarily unavailable after PostgreSQL commits, PostgreSQL booking integrity is preserved and the service returns an explicit secret-free `persistence_warning`. |

---

## 7. LangSmith Observability

All LangGraph nodes (`dispatcher`, `calling_agent`, `detail_agent`, `rag_agent`, `decision_agent`, `end_node`), `KnowledgeRetriever.retrieve`, and `WorkflowRunner` attach safe operational metadata (`workflow_id`, `thread_id`, `customer_id`, `visit_id`) with zero credentials or raw customer phone numbers.

- `configure_langsmith_tracing()` (`agents/llm_config.py`) **intentionally disables LangSmith uploads during `pytest`** (`PYTEST_CURRENT_TEST` guard) so automated tests remain fast, offline, and clean.
- Supports US, EU, and AWS US workspaces via `LANGSMITH_ENDPOINT` (e.g., `https://aws.api.smith.langchain.com`).
- Properly distinguishes Tracing-Only keys (`lsv2_tr_*`, upload-only) from full-access keys (`lsv2_pt_*` / `lsv2_sk_*`) in the Observability UI and verification script.
- **Captured Trace Evidence** (embedded in [docs/test_results.md](docs/test_results.md#langsmith-trace-evidence)):
  - [Successful LangGraph Execution Trace](docs/evidence/langsmith_successful_trace.png) — live multi-turn LangGraph run showing node and routing spans (`dispatcher` → `calling_agent` → `decision_agent` → `end_node`).
  - [Controlled Failure Trace (`IntentionalLangSmithVerificationError`)](docs/evidence/langsmith_failed_trace.png) — an intentional controlled synthetic failure generated via `python -m evaluation.verify_langsmith_live` to verify error observability in LangSmith, not an accidental application failure.

---

## 8. Setup & Run Instructions (Windows PowerShell, Python 3.12)

### 8.1 Create & Activate Virtual Environment

From the root directory of your cloned `shramii-voice-ai` repository:

```powershell
cd path\to\shramii-voice-ai
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version
```

### 8.2 Install Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 8.3 Configure Environment Variables (No Secrets Committed)

Copy the template file and fill in your local values in `.env` (`.env` is gitignored and must never be committed):

```powershell
Copy-Item .env.example .env
```

Set `GROQ_API_KEY` (required for live Detail Agent extraction and RAG answer generation) and, optionally, `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT=shramii-voice-ai`, and `LANGSMITH_ENDPOINT` (if using AWS US / EU).

When Groq is unavailable (for example, if `GROQ_API_KEY` is unset or an API error occurs), the application uses a conservative rule-based fallback (`SafeFallbackIntentClassifier`) for intent classification. Safety escalation and explicit opt-outs remain active, while ambiguous or uncertain messages may require customer clarification rather than altering an appointment.

### 8.4 Start PostgreSQL & MongoDB (Docker Compose)

```powershell
docker compose up -d
```

### 8.5 Initialize Database Schemas & Constraints

```powershell
.\.venv\Scripts\python.exe -m database.init_db
```

This idempotently creates the 6 PostgreSQL tables, applies `btree_gist` migration `001_add_technician_slot_overlap_exclusion`, and creates the 3 MongoDB collections with all 10 indexes.

### 8.6 Seed Demo Data (Fresh Database Only)

> **Warning:** Run `database.seed` **only on a fresh/unseeded database** (or when intentionally seeding a specific new date). Do not reseed a database whose live test interactions or audit records you want to preserve.

```powershell
# Default: seeds 14 synthetic customers, 3 technicians, 15 slots, 10 visits, 4 waiting-list rows for tomorrow IST
.\.venv\Scripts\python.exe -m database.seed

# Or seed for a specific Asia/Kolkata service date:
.\.venv\Scripts\python.exe -m database.seed --service-date 2026-12-28
```

### 8.7 Ingest the Multilingual RAG Knowledge Base

The first run downloads `paraphrase-multilingual-MiniLM-L12-v2` (~470 MB) into `.cache/huggingface` and indexes `rag/documents/faq.md` and `rag/documents/price_list.md` into `.chroma/` (`29` chunks):

```powershell
.\.venv\Scripts\python.exe -m rag.ingestion
```

Optional retrieval calibration check:

```powershell
.\.venv\Scripts\python.exe -m rag.smoke_test
.\.venv\Scripts\python.exe -m rag.smoke_test --live-llm
```

### 8.8 Launch the Streamlit Operations Dashboard

```powershell
.\.venv\Scripts\streamlit.exe run app.py --server.port 8501
```

Open `http://localhost:8501` in your browser.

---

## 9. Testing, Linting & Live Verification Commands

### Run Full Automated Test Suite (`pytest`)

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Latest verified result: **`196 passed, 0 failed, 0 skipped`** across all 17 test modules. Runs without Groq or LangSmith keys. Requires PostgreSQL and MongoDB to be running, and the knowledge base ingested (section 8.7). PostgreSQL tests use rolled-back savepoints and MongoDB test records are cleaned up on teardown.

### Run Static Linter (`ruff`)

```powershell
.\.venv\Scripts\ruff.exe check .
```

Latest verified result: **`All checks passed!` (0 errors)**.

### Run Live LangSmith Trace Verification (Requires `.env` Credentials)

Because `pytest` disables LangSmith tracing automatically, use the dedicated standalone verification module to test real LangSmith trace ingestion (one successful synthetic workflow trace + one controlled failure trace, with automatic rollback/cleanup):

```powershell
.\.venv\Scripts\python.exe -m evaluation.verify_langsmith_live
```

### Run Live Groq Verification (Requires `GROQ_API_KEY` in `.env`)

```powershell
.\.venv\Scripts\python.exe -m evaluation.verify_groq_live
```

---

## 10. Demo Data Description

All seeded records are 100% synthetic (non-real Bengaluru addresses and `+919000...` demo phone numbers masked in the UI):

- **3 Active Technicians:** *Rajesh Kumar Verma* (Refrigerators & Washing Machines), *Suresh Babu Nair* (Air Conditioners), *Amitabh Joshi* (Microwave Ovens & General Appliances).
- **15 Non-Overlapping Slots (09:00–19:00 IST):** 10 booked (`is_available = false`) + 5 open (`is_available = true`) with 30-minute travel buffers.
- **14 Unique Synthetic Customers:** 10 booked appointments (English & Hindi preferences) + 4 waiting-list customers (`urgent`, `high`, `normal` priorities).
- **MongoDB:** Starts empty until calls are simulated; transcripts, extracted details, and decision logs are generated exclusively from real workflow runs.

---

## 11. Current Limitations

- **Text & Transcript Simulation Only:** No real PSTN calling, SIP trunk, Twilio/Exotel webhook receiver, microphone audio capture, live ASR, or TTS playback is implemented yet (see [docs/voice_simulation_and_production_telephony.md](docs/voice_simulation_and_production_telephony.md)).
- **External Booking-Platform Integration Proposed Only:** Synchronization with external booking platforms or CRM APIs is documented as a proposed production extension in [docs/integration_design.md](docs/integration_design.md) and is **not implemented** in the current repository.
- **Demonstration Pricing Only:** `rag/documents/price_list.md` contains fictional INR demo estimates, not official commercial quotations.
- **Single-Tenant Local Deployment:** Designed for local Docker Compose + Streamlit execution without authentication/RBAC or multi-tenant isolation.
- **Tracing-Only LangSmith Keys:** When using `lsv2_tr_*` keys, traces upload via `POST /runs/multipart` (`HTTP 202`), while read-back APIs (`GET /runs`) intentionally return `403` and traces are inspected directly in the LangSmith web UI.
