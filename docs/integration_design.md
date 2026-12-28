# Shramii Voice AI — System & Integration Design

**Document Scope:** Technical architecture and integration specification for `shramii-voice-ai`.\
**Accuracy Policy:** Sections 1–16 document **currently implemented** modules, schemas, database tables, and runtime behaviors verified directly against the repository. Section 17 documents **proposed future production extensions** (external booking-platform/CRM synchronization, external telephony webhooks, ASR/TTS, REST API gateway, asynchronous notifications) which are **not** currently implemented.

---

## 1. System Architecture Overview (Implemented)

Shramii Voice AI is a layered Python 3.12 application without a separate FastAPI/REST server. The Streamlit operations console (`app.py`, `ui/`) invokes a unified LangGraph `StateGraph` (`graph/runner.py::WorkflowRunner`) and read/write backend services (`services/`) backed by three specialized data stores:

- **PostgreSQL 16** (SQLAlchemy 2.x + `psycopg_pool` + LangGraph `PostgresSaver`): Authoritative transactional system of record for customers, technicians, slots, visits, waiting list, call responses, and durable LangGraph checkpoints.
- **MongoDB 7** (PyMongo): Document store for chronological call transcripts, multi-turn structured extraction records, and idempotent agent decision / human-review audit logs.
- **ChromaDB** (`langchain-chroma` + local `paraphrase-multilingual-MiniLM-L12-v2` embeddings): Persistent local vector store for grounded bilingual FAQ and demonstration price-list retrieval.
- **Groq API** (`langchain-groq`, default `openai/gpt-oss-120b`): Structured extraction (`DetailAgent`) and strictly grounded answer generation (`RAGService`), configured centrally in `agents/llm_config.py`.
- **LangSmith** (optional): Trace ingestion for LangGraph nodes, retriever calls, and Groq invocations (`evaluation/verify_langsmith_live.py`).

---

## 2. Component Architecture Diagram (Implemented)

```mermaid
flowchart LR
    subgraph UI["Streamlit Frontend (Implemented)"]
        SIM["Call Simulator"]
        HR["Human Review"]
        OPS["Overview / Appointments / Schedule / KB / Workflow / Observability"]
    end

    subgraph GRAPH["LangGraph StateGraph (Implemented)"]
        DISP["dispatcher_node"]
        CALL["calling_agent_node"]
        DET["detail_agent_node"]
        RAG["rag_agent_node"]
        DEC["decision_agent_node"]
        HITL["human_handoff_node (interrupt/resume)"]
        ENDN["end_node"]
    end

    subgraph SERVICES["Deterministic & AI Services (Implemented)"]
        CS["CallService + CallingAgent"]
        DS["DetailService + DetailAgent"]
        RS["RAGService + KnowledgeRetriever"]
        DECS["DecisionService + DecisionAgent"]
        SCH["Scheduling Engine (services/scheduler.py)"]
    end

    subgraph STORES["Persistence & AI Providers (Implemented)"]
        PG["PostgreSQL 16 (6 Business Tables + 4 Checkpoint Tables)"]
        MG["MongoDB 7 (3 Audit Collections)"]
        CH["ChromaDB (.chroma / 29 Chunks)"]
        GQ["Groq API (openai/gpt-oss-120b)"]
        LS["LangSmith (Optional Ingestion)"]
    end

    SIM --> DISP
    HR --> HITL
    OPS --> PG
    OPS --> MG
    OPS --> CH

    DISP --> CALL
    DISP --> DET
    DISP --> RAG
    DISP --> DEC

    CALL --> CS
    DET --> DS
    RAG --> RS
    DEC --> DECS
    HITL --> DECS

    CS --> SCH
    DECS --> SCH

    SCH --> PG
    DISP -. "PostgresSaver" .-> PG
    CS --> MG
    DS --> MG
    DECS --> MG
    RS --> CH
    DS --> GQ
    RS --> GQ
    GRAPH -. "Optional Trace Upload" .-> LS
```

---

## 3. Agent Responsibilities (Implemented)

1. **Calling Agent (`agents/calling_agent.py`, `agents/intent_classifier.py`, `services/call_service.py`):**
   - Localized outbound confirmation greeting (`en`, `hi`, `hinglish`).
   - Deterministic IVR keypad parsing (`1` Confirm, `2` Cancel, `3` Reschedule, `7`/other invalid keys) without LLM calls.
   - Dynamic multilingual natural-language intent, safety, DNC, and slot-preference classification via `GroqIntentClassifier` (with dynamic `Asia/Kolkata` current date and weekday injection into the classification prompt) plus conservative `SafeFallbackIntentClassifier` for offline/error resilience.
   - Defensive guards preventing false Do-Not-Call triggers on ordinary negated call statements, preventing accidental cancellation/slot release on negated cancellations (`"Please don't cancel my visit."`, `"Cancel mat karo."`, `"मुझे मेरी बुकिंग रद्द नहीं करनी है।"`), and refusing to map unrecognized dates silently back onto the original appointment date.
   - Persists PostgreSQL `call_responses` and appends MongoDB `call_transcripts`.
2. **Detail Agent (`agents/detail_agent.py`, `services/detail_service.py`):**
   - Collects three required repair fields after confirmation/reschedule: `appliance_problem`, `service_address`/`address_landmark`, and `preferred_time_text`.
   - Uses `build_structured_groq_runnable(RawDetailLLMOutput)` (`method="json_schema", strict=True` where supported, `temperature=0.0`).
   - Merges multi-turn updates non-destructively, asks only for remaining missing fields, flags ambiguous time windows (`"after lunch, maybe"`), and runs deterministic safety-hazard detection (`burning_smell`, `smoke`, `sparks`, `electric_shock`, `abnormal_overheating`).
   - Updates customer-supplied fields on PostgreSQL `visits` and upserts MongoDB `extracted_details`.
3. **Decision Agent (`agents/decision_agent.py`, `services/decision_service.py`):**
   - Stateless deterministic rule engine (no LLM involvement in slot allocation or booking rules).
   - Evaluates safety hazards first (`URGENT_SAFETY`), then Do-Not-Call, unsupported RAG questions, post-confirmation reconsideration, unclear time clarification/escalation, cancellation + waiting-list promotion, rescheduling, confirmation, status-aware `No Answer`, and invalid-key retries (`>= 3` escalates).
   - Delegates all slot mutations to `services/scheduler.py` and writes idempotent MongoDB `agent_decision_logs`.

---

## 4. LangGraph Shared State & Conditional Routing (Implemented)

- **State Schema (`graph/state.py::ShramiiWorkflowState`):** JSON-serializable `TypedDict` storing thread/customer/visit identity, per-turn inputs, serialized agent outputs (`call_session`, `call_result`, `detail_state`, `extracted_details`, `rag_result`, `decision_result`), human handoff metadata, and append-only `operator.add` lists (`event_history`, `agent_execution_history`). No live database sessions, PyMongo clients, or LLM objects are stored in state.
- **Conditional Edges (`graph/routing.py`):**
  - `route_from_dispatcher`: routes `start_call`/`menu_response`/`no_answer` → `calling_agent`, `customer_question` → `rag_agent`, `detail_response` → `detail_agent`, `reschedule_acceptance` → `decision_agent`, and `customer_message` → `detail_agent` (unless `_is_call_level_interruption` detects DNC, change-of-mind, or pricing questions, which route to `calling_agent`).
  - `route_from_calling_agent`: routes `PROCEED_TO_DETAIL_COLLECTION` → `detail_agent`, `ROUTE_TO_RAG_QA` → `rag_agent`, `TRIGGER_WAITING_LIST_ALLOCATION` / `END_CALL_NO_ANSWER` / `END_CALL_DO_NOT_CALL` / `END_CALL_CANCELLED` / `invalid_attempts >= 3` → `decision_agent`, otherwise `end_node`.
  - `route_from_detail_agent`: routes `ESCALATE_URGENT_SAFETY`, `HANDOFF_TO_DECISION_AGENT`, or `requires_human=True` → `decision_agent`, otherwise `end_node`.
  - `route_from_rag_agent`: routes unsupported/handoff answers → `decision_agent`, supported answers → `end_node`.
  - `route_from_decision_agent`: routes `ROUTE_TO_HUMAN_QUEUE` → `human_handoff`, otherwise `end_node`.
  - `human_handoff` → `end_node` → `END`.

---

## 5. Internal Interfaces & Event Types (Implemented)

There are currently **no public HTTP/REST endpoints or webhook routes**. All interactions enter through `graph.runner.WorkflowRunner`:

| Method on `WorkflowRunner` | `WorkflowEventType` | Purpose |
| :--- | :--- | :--- |
| `start_workflow(customer_id, visit_id, thread_id, service_date, channel, trace_id)` | `start_call` | Initializes call session, greeting, and checkpointed thread. |
| `submit_menu_response(thread_id, pressed_key)` | `menu_response` | Processes IVR keypad input (`1`, `2`, `3`, `7`, etc.). |
| `submit_customer_message(thread_id, message, input_source)` | `customer_message` | Routes free-text or pasted speech transcripts across Calling/Detail/RAG. |
| `submit_detail_response(thread_id, message, input_source)` | `detail_response` | Direct detail-collection turn. |
| `submit_customer_question(thread_id, question)` | `customer_question` | Direct FAQ/pricing question to RAG node. |
| `accept_reschedule_slot(thread_id, target_slot_id)` | `reschedule_acceptance` | Executes transactional slot reschedule via `DecisionService`. |
| `simulate_no_answer(thread_id, note)` | `no_answer` | Records `NO_ANSWER` and preserves persisted visit status. |
| `resume_human_review(thread_id, resolution)` | `human_resolution` (`Command(resume=...)`) | Validates `HumanResolutionInput` and resumes paused `human_handoff`. |

---

## 6. Relational Database Schema & Relationships (Implemented — PostgreSQL)

Defined in `database/models.py` and `database/migrations.py`:

| Table | Primary & Key Columns | Foreign Keys / Constraints |
| :--- | :--- | :--- |
| **`customers`** | `id`, `full_name`, `phone` (`UNIQUE`), `preferred_language`, `do_not_call` (`BOOLEAN`), `created_at`, `updated_at` | `uq_customers_phone`, `ix_customers_do_not_call` |
| **`technicians`** | `id`, `full_name`, `phone` (`UNIQUE`), `specialization`, `is_active` (`BOOLEAN`), `created_at`, `updated_at` | `uq_technicians_phone`, `ix_technicians_is_active` |
| **`technician_slots`** | `id`, `technician_id`, `slot_date`, `start_time`, `end_time`, `is_available` (`BOOLEAN`) | FK `technician_id → technicians.id (RESTRICT)`; `ck_technician_slots_end_after_start`; `uq_technician_slots_tech_date_start`; **GiST exclusion** `excl_technician_slots_no_overlap` (`[start, end)` per technician) |
| **`visits`** | `id`, `customer_id`, `slot_id` (nullable), `appliance_type`, `problem_description`, `service_address`, `address_landmark`, `preferred_time_text`, `status` (`visit_status_enum`) | FK `customer_id → customers.id (RESTRICT)`; FK `slot_id → technician_slots.id (SET NULL)`; **`uq_visits_slot_id` (`UNIQUE (slot_id)`)** |
| **`waiting_list`** | `id`, `customer_id`, `requested_date`, `appliance_type`, `issue_description`, `preferred_time_text`, `priority` (`waiting_list_priority_enum`), `status` (`waiting_list_status_enum`) | FK `customer_id → customers.id (RESTRICT)`; composite index `ix_waiting_list_date_status_priority` |
| **`call_responses`** | `id`, `customer_id`, `visit_id` (nullable), `response_type` (`call_response_type_enum`), `channel` (`communication_channel_enum`), `raw_input`, `pressed_key`, `created_at` | FK `customer_id → customers.id (RESTRICT)`; FK `visit_id → visits.id (SET NULL)` |
| **LangGraph Checkpointer** | `checkpoints`, `checkpoint_blobs`, `checkpoint_writes`, `checkpoint_migrations` | Managed automatically by `PostgresSaver.setup()` (`graph/checkpointer.py`) |

---

## 7. PostgreSQL Transaction & Scheduling Safety (Implemented)

Implemented in `services/scheduler.py`:
- **Canonical Row Locking:** `reserve_slot`, `release_slot`, `reschedule_visit`, and `allocate_waiting_list_slot` acquire `SELECT ... FOR UPDATE` locks in canonical order (`Visit`/`WaitingList` → `TechnicianSlot` sorted by ascending `id` → `Technician` sorted by ascending `id`) to eliminate deadlocks and race conditions.
- **Database-Engine Double-Booking Guards:** `uq_visits_slot_id` prevents two visits referencing the same slot; `excl_technician_slots_no_overlap` (PostgreSQL `btree_gist`) rejects overlapping intervals while allowing adjacent slots (e.g., `09:00–10:30` and `10:30–12:00`).
- **Atomic Rescheduling Rollback:** `reschedule_visit()` temporarily clears `visit.slot_id`, releases old slot, binds target slot, and commits in a single transaction; any failure rolls back completely so the original booking is never lost.

---

## 8. MongoDB Document Structures (Implemented)

Defined in `database/mongodb.py` (3 collections, 10 custom indexes):

- **`call_transcripts` (`CallTranscriptDocument`):** `customer_id`, `visit_id`, `messages[]` (`speaker`, `message_content`, `language`, `timestamp`), `language`, `channel`, `langsmith_trace_id`, `timestamp`.
- **`extracted_details` (`ExtractedDetailsDocument`):** `customer_id`, `visit_id`, `appliance_problem`, `address_landmark`, `preferred_time`, `extracted_json` (full `DetailExtraction` dict), `extraction_metadata` (`session_id`, `turn_count`, `conversation_history`, `langsmith_trace_id`), `timestamp`.
- **`agent_decision_logs` (`AgentDecisionLogDocument`):** `customer_id`, `visit_id`, `agent_name`, `decision`, `reason`, `requires_human`, `urgency_level`, `decision_metadata` (`dedup_key`, `escalation_category`, `human_review_status`, `recommended_human_action`, `original_customer_message`, `appliance_type`, `thread_id`, `workflow_id`, `preserved_visit_status`, `human_resolution`, `resolved_at`), `langsmith_trace_id`, `timestamp`.

---

## 9. RAG Retrieval & Unsupported-Question Handoff (Implemented)

- `KnowledgeRetriever.retrieve()` (`rag/retriever.py`) searches ChromaDB (`shramii_knowledge_base`, `top_k=4`, `min_relevance_threshold=0.42`) using normalized local multilingual embeddings (`paraphrase-multilingual-MiniLM-L12-v2`).
- Queries scoring `< 0.42` return `is_supported=False` without calling Groq.
- Inside the LangGraph workflow, `rag_agent_node` invokes `RAGService` with `log_handoff=False` so `decision_agent_node` → `human_handoff_node` logs **exactly one authoritative, thread-linked escalation record** in MongoDB (preventing duplicate unlinked RAG handoff logs).
- A post-generation regex currency check rejects any LLM response mentioning an INR amount absent from retrieved chunks.

---

## 10. Human-in-the-Loop Interrupt & Resume Flow (Implemented)

1. `decision_agent_node` emits `DecisionNextAction.ROUTE_TO_HUMAN_QUEUE`.
2. `human_handoff_node` (`graph/nodes.py`) idempotently persists the escalation record (`record_human_escalation` with `thread_id`, `workflow_id`, `appliance_type`, `extracted_details`) **before** calling `interrupt(review_payload)`.
3. LangGraph checkpoints the paused thread in PostgreSQL (`snap.next == ("human_handoff",)`).
4. In **Human Review** (`ui/pages/human_review.py`), the operator inspects the prominently displayed appliance, original customer question, escalation reason, and extracted details, enters a mandatory explicit `reviewer_note`, and submits.
5. `WorkflowRunner.resume_human_review()` validates `HumanResolutionInput` (stripping and rejecting blank notes) and invokes `Command(resume=...)`.
6. `DecisionService.resolve_human_escalation()` preserves the historical MongoDB escalation (`requires_human=True` audit trail), updates `decision_metadata.human_review_status` and `decision_metadata.human_resolution`, and transitions any `VisitStatus.ESCALATED` visit in PostgreSQL consistently.

---

## 11. Error Handling & Retries (Implemented)

- **Groq API Retries & Timeout:** `build_chat_groq()` sets `request_timeout=30.0` and `max_retries=2`. Missing credentials raise `GroqConfigurationError` (surfaced cleanly in UI without fabricating outputs).
- **Cross-Database Failure Isolation:** PostgreSQL writes commit first. If MongoDB fails afterward, `CallService` and `DetailService` preserve the PostgreSQL transaction and return `mongodb_persisted=False` with a secret-free `persistence_warning`.
- **ChromaDB / RAG Failure Fallback:** Any ChromaDB or Groq generation exception gracefully returns `is_supported=False, requires_human=True` so customer calls never crash or guess answers.
- **Invalid Input Retries:** Calling Agent tracks `invalid_attempts`; invalid keypad inputs (`< 3`) repeat localized options without modifying the visit, escalating to Human Review at `>= 3`. Ambiguous time preferences track `clarification_attempts` and escalate at `>= 2`.

---

## 12. Idempotency & Duplicate Prevention (Implemented)

- **Decision & Escalation Deduplication:** `DecisionService` computes deterministic `dedup_key` values:
  - Human escalations: `{customer_id}:{visit_id}:{decision}:{escalation_category}` (scoped to unresolved pending escalations via `unresolved_human_escalation_filter`).
  - `No Answer` decisions: `{customer_id}:{visit_id}:hold_pending_no_answer:{preserved_visit_status}:{assigned_slot_id}:{replacement_visit_id}`.
  - Other decisions: `{customer_id}:{visit_id}:{decision}:{assigned_slot_id}:{replacement_visit_id}`.
- **Duplicate Call Start Guard:** `dispatcher_node` checks `state.get("call_session") is not None` before routing `START_CALL`.
- **Transcript & Prompt Deduplication:** Calling Agent emits a concise confirmation acknowledgment only; Detail Agent emits a single appliance-problem prompt; UI merges `call_transcripts` and `detail_state.history` chronologically without duplicating turns across Streamlit reruns.
- **Idempotent Seed & RAG Ingestion:** `database/seed.py` and `rag/ingestion.py` use deterministic keys and SHA-256 content versions so repeated runs never create duplicate entities or chunks.

---

## 13. No Answer Handling (Implemented)

- `CallService.simulate_no_answer()` logs `CallResponseType.NO_ANSWER` in PostgreSQL and appends a system/agent transcript turn in MongoDB without altering `visit.status` or `visit.slot_id`.
- `DecisionService.execute_decision()` reads live PostgreSQL `visit.status` into `DecisionInput.current_visit_status`, and `DecisionAgent.build_no_answer_reason()` generates a status-accurate reason (e.g., preserving `pending_confirmation`, `confirmed`, `rescheduled`, `reschedule_requested`, `escalated`, etc.).
- Never releases the slot or promotes waiting-list customers; persists `decision_metadata.preserved_visit_status`, `requires_human=False`, `human_review_status="not_required"`, and `next_action="wait_for_retry_or_followup"`.

---

## 14. Do Not Call Enforcement (Implemented)

- Explicit opt-out requests (`"Please don't call me again."`, `"Stop contacting me."`, `"Aage se call mat karna"`, `"मुझे दोबारा कॉल न करें।"`, `"Remove my number"`) set `customers.do_not_call = True` in PostgreSQL.
- Ordinary statements combining negation with the word `"call"` (e.g., `"I did not get your call."`, `"I can't hear you on this call."`, `"I didn't receive your call."`) are **not** treated as opt-outs and request clarification instead of mutating `customers.do_not_call`. Uncertain/hedged opt-outs (e.g., `"Maybe don't call me during work hours?"`) also request explicit clarification before persisting DNC.
- `DecisionAgent` emits `DecisionType.RESPECT_DO_NOT_CALL`, `requires_human = False`, `human_review_status = "not_required"`, `next_action = "stop_automated_outreach"` — completing cleanly without pausing LangGraph or cluttering the Human Review queue.
- Any subsequent call attempt raises `CustomerDoNotCallError` in `CallService.start_call()`, setting `InteractionStatus.BLOCKED`.

---

## 15. Safety Hazards & Urgent Escalation (Implemented)

- Centralized safety hazard detection (`agents/intent_classifier.py::assess_safety_fallback`, shared by `CallingAgent`, `DetailAgent`, and `RAGService`) inspects customer messages in English, Hindi, and Hinglish for `burning_smell` (including `"Something is burning."`, `"The wire is melting."`, `"The plug is melting."`), `smoke`, `sparks`, `electric_shock` (`UrgencyLevel.CRITICAL`), and `abnormal_overheating` (`UrgencyLevel.HIGH`).
- Local clause-scoped denial checks avoid unnecessary escalation when a customer clearly denies hazards (e.g., `"There is no smoke and no burning smell."`), while mixed or ambiguous hazard descriptions continue to escalate conservatively.
- Short-circuits Calling, Detail, and RAG answer generation (never offering DIY electrical troubleshooting).
- Marks PostgreSQL `visits.status = VisitStatus.ESCALATED` (preserving `slot_id`), logs a `CRITICAL` `URGENT_SAFETY` escalation in MongoDB, and pauses LangGraph at `human_handoff`.

---

## 16. Waiting-List Promotion (Implemented)

- When a customer cancels (`2` / cancellation intent), `CallService` calls `services.scheduler.release_slot(visit.id, final_status=VisitStatus.CANCELLED)`, preserving the cancelled visit and freeing `slot.is_available = True`.
- `DecisionService._execute_cancel_and_reassign()` invokes `allocate_best_waiting_list_customer(freed_slot_id, visit_status=VisitStatus.PENDING_CONFIRMATION)`:
  - Ranks candidates deterministically by `priority` (`urgent > high > normal > low`), exact `requested_date`, compatible technician `specialization`, preferred time window, and FIFO `created_at`.
  - Creates a **new** `Visit` in `pending_confirmation` status, marks `WaitingList.status = assigned`, reserves the slot atomically, and emits `DecisionNextAction.NOTIFY_REPLACEMENT_CUSTOMER` (notification pending).

---

## 17. Proposed Production Integration Architecture (**FUTURE EXTENSION — NOT CURRENTLY IMPLEMENTED**)

> **Disclaimer:** None of the external booking-platform integrations, external HTTP APIs, telephony webhooks, ASR/TTS pipelines, or outbound notification workers described below exist in the current repository. They are **proposed architecture only (not implemented)** representing the recommended production evolution around the existing `WorkflowRunner` and service layer.

### 17.1 Proposed External Booking-Platform & Telephony Integration (Twilio / Exotel / External CRM — Proposed, Not Implemented)

```mermaid
flowchart LR
    BP["External Booking Platform / CRM (Proposed — Not Implemented)"] <-->|REST / Outbox Sync (Proposed)| GW["FastAPI Integration & Webhook Gateway (Proposed)"]
    TEL["Twilio / Exotel PSTN Gateway (Proposed)"] -->|Signed HTTPS Webhook| GW
    GW -->|Verify Signature & Idempotency Key| WR["Existing LangGraph WorkflowRunner"]
    GW -->|Stream Audio / Transcripts| ASR["Streaming ASR + TTS Engine (Proposed)"]
    WR --> PG["Existing PostgreSQL + PostgresSaver"]
    WR --> MG["Existing MongoDB Audit Logs"]
    WR -->|Event Outbox| NOTIF["WhatsApp / SMS Notification Worker (Proposed)"]
```

- **Proposed External Booking-Platform Integration (Not Implemented):**
  - Inbound booking sync (`POST /integrations/bookings/sync` — proposed): Upsert external booking IDs, customer contact preferences, and technician slot inventory into PostgreSQL while preserving `uq_visits_slot_id` and `excl_technician_slots_no_overlap`.
  - Outbound status push via transactional outbox (proposed): Publish confirmed, cancelled, rescheduled, Do-Not-Call, and human-escalation outcomes back to an external booking/CRM platform with idempotent delivery keys.
- **Proposed Webhook Endpoints (Not Implemented):**
  - `POST /webhooks/telephony/call-status` — Maps provider call status callbacks (`ringing`, `in-progress`, `no-answer`, `busy`, `failed`, `completed`) to `WorkflowRunner.simulate_no_answer()` or terminal call cleanup.
  - `POST /webhooks/telephony/dtmf` — Maps DTMF digits (`Digits=1|2|3|7`) to `WorkflowRunner.submit_menu_response(thread_id, digits)` and returns TwiML/Exotel XML prompts.
  - `POST /webhooks/telephony/speech` — Accepts live ASR transcripts (with language detection `en-IN`/`hi-IN`) and calls `WorkflowRunner.submit_customer_message(thread_id, transcript, input_source=DetailInputSource.SPEECH_TRANSCRIPT)`.
- **Security & Webhook Authentication (Proposed):**
  - Validate `X-Twilio-Signature` (HMAC-SHA1/SHA256) or Exotel webhook HMAC tokens using raw request bodies before processing.
  - Use provider `CallSid` + `SequenceNumber` as an idempotency key in Redis/PostgreSQL to drop retried webhook deliveries.
- **Consent, Compliance & DND/TRAI Rules (Proposed):**
  - Enforce TRAI DND registry lookup and local `customers.do_not_call` checks *before* issuing outbound `Calls.create()` API requests.
  - Restrict outbound dialing windows to permitted IST hours (e.g., 09:00–20:00 IST) with maximum retry caps and exponential backoff for `no-answer`/`busy` outcomes.
- **Failure Handling & Dead-Letter Recovery (Proposed):**
  - Return graceful localized voice fallback ("Connecting you to a specialist") if Groq exceeds a strict 2.5s telephony latency budget.
  - Route failed MongoDB audit writes or replacement-customer notification events (`NOTIFY_REPLACEMENT_CUSTOMER`) to a transactional PostgreSQL outbox table processed by an idempotent background worker.
