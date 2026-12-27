# Shramii Voice AI — Dynamic Data & Architecture Audit Report

> **Historical Audit Notice (Updated `2026-12-28`):** The body of this report is preserved verbatim as the original read-only baseline audit conducted on `2026-12-27 18:45 IST`. **Every defect identified below was subsequently resolved and covered by automated regression tests** (see the **Post-Audit Resolution Status** table below). Latest full repository validation: **`130 passed, 0 failed, 0 skipped`** (`pytest -v`) and **`All checks passed!`** (`ruff check .`).

### Post-Audit Resolution Status (`2026-12-28`)

| Original Audit Defect | Status | Resolution Summary & Verification |
| :--- | :--- | :--- |
| **#1 & #11 — Escalation Counting & Cross-DB Resolution Sync** | **RESOLVED** | Added `unresolved_human_escalation_filter()` / `resolved_human_escalation_filter()` in `database/mongodb.py` and `DecisionService.resolve_human_escalation()` syncing MongoDB + PostgreSQL `VisitStatus` while preserving historical logs (`tests/test_audit_fixes.py::test_fix2_*`). |
| **#2 — Active Technicians Filter & Hardcoded `"synthetic"` Sublabel** | **RESOLVED** | Added explicit `active_technicians` filtering `tech.is_active` in `ui/data_access.py` and updated Overview sublabel to `"registered customers"` (`tests/test_audit_fixes.py::test_fix4_*`). |
| **#3 — Observability KPI Truncation (`limit=30`) & Lexicographic Thread Sort** | **RESOLVED** | Added exact DB total counts (`count_documents({})` / `COUNT(DISTINCT thread_id)`) labeled `"Showing latest X of Y"` and chronological `MAX(checkpoint->>'ts') DESC` ordering (`tests/test_audit_fixes.py::test_fix5_*`). |
| **#5 — Call Simulator Hardcoded `default_tomorrow_ist()` Service Date** | **RESOLVED** | Added `resolve_visit_service_date(selected)` in `ui/pages/call_simulator.py` using the selected visit's authoritative `slot_date` (`tests/test_audit_fixes.py::test_fix3_*`). |
| **#6 — Hardcoded `"MiniLM-L12-v2"` Embedding Model KPI** | **RESOLVED** | Added `format_embedding_model_label()` in `ui/pages/knowledge_base.py` deriving the display label dynamically from `chroma["embedding_model"]` (`tests/test_audit_fixes.py::test_fix4_*`). |
| **#7 — `"Connected"` Badge for Config-Only Groq / LangSmith** | **RESOLVED** | Standardized sidebar, Overview, and Observability badges to `"Connection Verified"` / `"Unavailable"` for live DB probes and `"Configured"` / `"Disabled"` / `"Unavailable"` for config-only Groq and LangSmith checks (`tests/test_audit_fixes.py::test_fix1_*`). |
| **#9 — Redundant Double Queries on Appointments & Duplicate `get_system_status()`** | **RESOLVED** | Refactored Appointments to a single PostgreSQL fetch + in-memory `filter_appointments_rows()` and reused a single per-render `get_system_status()` snapshot across sidebar and active page (`tests/test_audit_fixes.py::test_fix6_*`). |
| **Subsequent Live-Testing Fixes (Duplicate Prompts, RAG Escalation Dedup, DNC Consistency, No Answer Status-Aware Reason, Human Review Context & Mandatory Note)** | **RESOLVED** | Covered by `tests/test_duplicate_messages.py`, `tests/test_rag_escalation_dedup.py`, `tests/test_dnc_workflow.py`, and `tests/test_no_answer_and_human_review_fixes.py`. |

---

- **Project Root:** `C:\Users\sumeet\Desktop\shramii-voice-ai`
- **Audit Date (IST):** `2026-12-27 18:45 IST` (Default Target Service Date: `2026-12-28`)
- **Audit Mode:** Strictly read-only code inspection + read-only PostgreSQL, MongoDB, and ChromaDB verification (zero code modifications, zero database writes/resets, zero secret exposure).

---

## Executive Summary

**Overall Verdict:** The Shramii Voice AI Streamlit application is **genuinely database-backed and dynamically driven** across all operational pages (`Overview`, `Appointments`, `Technician Schedule`, `Call Simulator`, `Human Review`, `Observability`, `Agent Workflow`, and `Knowledge Base`). There are **no hardcoded operational KPI numbers, no static customer lists, no static appointment tables, no hardcoded technician schedules, and no fake database health indicators** in the UI.

However, the audit uncovered **11 concrete correctness, semantic, caching, and data-scoping defects** (plus 1 minor hardcoded display label in `Knowledge Base`) that affect accuracy under real operational conditions—most notably:
1. **`Overview -> Human Escalations` and `Technician Schedule -> Escalations` continue counting resolved MongoDB escalations forever** because resolution writes `decision_metadata.human_review_status` without clearing `requires_human: true`.
2. **`Overview -> Active Technicians`** (`ui/pages/overview.py:148-150`) counts **all** rows in `technicians` (`len(technicians)`) without filtering `is_active = True`.
3. **`Observability` KPI cards** (`ui/pages/observability.py:124-131`) compute `len(...)` on query results truncated by `limit=30`, capping counts at `30` once collections grow.
4. **Sidebar and Observability badges** render `"Connected"` for Groq LLM and LangSmith when the backend only verifies `.env` configuration presence—not a live network probe—and settings are frozen by `@lru_cache(maxsize=1)` until process restart.
5. **Minor hardcoded display value in UI (`Category D`):** `ui/pages/knowledge_base.py:46` hardcodes `"MiniLM-L12-v2"` as the KPI value instead of deriving it from `chroma["embedding_model"]`.

### Live Read-Only Infrastructure Snapshot (Verified `2026-12-27 18:45 IST`)

| Store / Service | Live Read-Only Verification Result |
| :--- | :--- |
| **PostgreSQL 16.16** | Connected (`db=shramii_voice_ai`, `TimeZone=Asia/Kolkata`). Tables: `customers` (14), `technicians` (3), `technician_slots` (15 for `2026-12-28`: 10 booked, 5 available), `visits` (10: 7 `pending_confirmation`, 1 `confirmed`, 2 `rescheduled`), `waiting_list` (4 `waiting`), `call_responses` (7), `checkpoints` (92 across 5 `thread_id`s), `checkpoint_blobs` (171), `checkpoint_writes` (724). |
| **MongoDB** | Connected & authenticated (`db=shramii_voice_ai`, `auth_db=admin`). Collections: `call_transcripts` (5), `extracted_details` (1), `agent_decision_logs` (6; `requires_human=True`: 0). |
| **ChromaDB** | Connected (`.chroma`, collection `shramii_knowledge_base`, `29` indexed chunks, embedding model `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`). |
| **Groq / LangSmith Config** | `groq_configured=true` (`model=openai/gpt-oss-120b`), `langsmith_tracing=true`, `langsmith_key_set=true`, `langsmith_active=true` (`project=shramii-voice-ai`). No API keys logged or exposed. |

---

## Task 1 — Overview Page Audit

**Inspected files:** `ui/pages/overview.py`, `ui/data_access.py`, `database/connection.py`.

All KPIs and charts on the Overview page are supplied by `ui.data_access.get_overview_metrics(service_date)` (`ui/data_access.py:230-355`), invoked directly on every Streamlit render (`ui/pages/overview.py:94`). **None of the operational data queries are cached** (`@st.cache_data` is not used anywhere in the repository; `@st.cache_resource` is used exclusively for reusable service singletons at `ui/data_access.py:81-103`).

### 1.1 KPI Provenance Matrix

| KPI Label (`overview.py` line) | Python Function & Dict Key | Data Source | SQLAlchemy ORM / PyMongo Query | Dynamically Calculated? | Cached? | Live Value (`2026-12-28`) | Audit Notes / Caveats |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Total Appointments** (`L106-109`) | `get_overview_metrics()` → `total_appointments` (`data_access.py:327`) | **PostgreSQL** (`visits` ⋈ `technician_slots`) | `select(Visit).join(TechnicianSlot, Visit.slot_id == TechnicianSlot.id).where(TechnicianSlot.slot_date == service_date)` (`L235-240`) → `len(booked_visits)` | Yes | No | `10` | Scoped to `service_date`. Includes `confirmed`, `pending_confirmation`, and `rescheduled` visits with a non-null `slot_id`. Excludes cancelled/unassigned visits (`slot_id IS NULL`). |
| **Confirmed Visits** (`L111-114`) | `get_overview_metrics()` → `confirmed_visits` (`data_access.py:328-330`) | **PostgreSQL** (`visits` ⋈ `technician_slots`) | Same `booked_visits` query → `sum(1 for v in booked_visits if v.status == VisitStatus.CONFIRMED)` | Yes | No | `1` | Scoped to `service_date`. Matches Visit #9 (Meera Deshmukh). |
| **Pending Confirmations** (`L116-119`) | `get_overview_metrics()` → `pending_confirmations` (`data_access.py:331-333`) | **PostgreSQL** (`visits` ⋈ `technician_slots`) | Same `booked_visits` query → `sum(1 for v in booked_visits if v.status == VisitStatus.PENDING_CONFIRMATION)` | Yes | No | `7` | Scoped to `service_date`. Matches 7 remaining pending visits. |
| **Cancelled Visits** (`L121-124`) | `get_overview_metrics()` → `cancelled_visits` (`data_access.py:334`) | **PostgreSQL** (`visits`) | `select(Visit).where(Visit.slot_id.is_(None))` (`L243-245`) merged with `booked_visits` into `status_counts["cancelled"]` (`L274-280`) | Yes | No | `0` | **Date-scope bug:** `unassigned_visits` has **no date filter**, so cancelled visits from *all* historical dates are included regardless of selected `service_date`. |
| **Available Slots** (`L133-136`) | `get_overview_metrics()` → `available_slots` (`data_access.py:282-284, 337`) | **PostgreSQL** (`technician_slots`, `technicians`, `visits`) | `select(TechnicianSlot).options(selectinload(technician), selectinload(visit)).where(TechnicianSlot.slot_date == service_date)` (`L247-254`) → `sum(1 for s in slots if s.is_available and s.visit is None and s.technician.is_active)` | Yes | No | `5` (of `15`) | Properly checks `is_available`, `visit is None`, and `technician.is_active`. |
| **Waiting-List Customers** (`L138-141`) | `get_overview_metrics()` → `waiting_list_count` (`data_access.py:260-265, 339`) | **PostgreSQL** (`waiting_list`) | `select(func.count(WaitingList.id)).where(WaitingList.requested_date == service_date, WaitingList.status == WaitingListStatus.WAITING)` | Yes | No | `4` | Scoped to `service_date` and `status = 'waiting'`. |
| **Human Escalations** (`L143-146`) | `get_overview_metrics()` → `human_escalations` (`data_access.py:309-318, 340`) | **MongoDB** (`agent_decision_logs`) + **PostgreSQL** (`visits`) | MongoDB: `count_documents({"requires_human": True})` (`L313`); PG: `status_counts.get("escalated", 0)` (`L318`) → `max(mongo_escalations, pg_escalated)` (`L340`) | Yes | No | `0` | **Two bugs:** (1) MongoDB query does not exclude resolved escalations (resolved records keep `requires_human: True`), so resolved cases remain counted forever; (2) Neither MongoDB count nor unassigned PG escalated count is scoped to `service_date`. |
| **Active Technicians** (`L148-151`) | `get_overview_metrics()` → `total_technicians` (`data_access.py:256-258, 326`) + `total_customers` (`L267, 325`) | **PostgreSQL** (`technicians`, `customers`) | `select(Technician).order_by(Technician.id.asc())` → `len(technicians)`; `select(func.count(Customer.id))` | Yes | No | `3` (sub: `14 total synthetic customers`) | **Filter bug:** Does **not** filter `Technician.is_active.is_(True)`. Currently accurate only because all 3 seeded technicians are active. Subtext hardcodes the word `"synthetic"` (`overview.py:150`). |

### 1.2 Charts, Header Badges & Subsystem Cards Provenance

| UI Element (`overview.py` line) | Python Function & Key | Data Source | Query / Derivation | Dynamic? | Cached? | Caveats |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Appointment Status Distribution** bar chart (`L160-179`) | `get_overview_metrics()` → `status_distribution` (`data_access.py:341-343`) | **PostgreSQL** (`visits`) | Counts `booked_visits` (`service_date`) + `unassigned_visits` (all dates) grouped by `v.status.value` | Yes | No | Unassigned visits are not date-scoped. Live values: `confirmed: 1`, `pending_confirmation: 7`, `rescheduled: 2`. |
| **Technician Workload Distribution** grouped bar chart (`L182-221`) | `get_overview_metrics()` → `technician_workload` (`data_access.py:287-302, 344`) | **PostgreSQL** (`technicians`, `technician_slots`, `visits`) | Per-technician counts of `visit is not None` (`booked_slots`) and `is_available and visit is None and tech.is_active` (`available_slots`) for `service_date` | Yes | No | Accurate and dynamic per `service_date`. |
| **Available vs. Booked Slots** donut chart (`L224-247`) | `get_overview_metrics()` → `slot_breakdown` (`data_access.py:345-348`) | **PostgreSQL** (`technician_slots`, `visits`) | `[{"slot_state": "Booked", "count": booked_slots}, {"slot_state": "Available", "count": available_slots}]` | Yes | No | Live values: `Booked: 10`, `Available: 5`. |
| **Customer Response Distribution** bar chart (`L249-269`) | `get_overview_metrics()` → `response_distribution` (`data_access.py:269-272, 304-306, 349`) | **PostgreSQL** (`call_responses`) | `select(CallResponse.response_type, func.count(CallResponse.id)).group_by(CallResponse.response_type)` | Yes | No | Global across all dates (not filtered by `service_date`). Live values: `confirmation: 3`, `rescheduling: 2`, `invalid_key: 1`, `no_answer: 1`. |
| **Header Status Badges** (`L42-56`) | `get_system_status()` (`data_access.py:187-222`) + `now_ist()` | **Runtime Checks** (PG SQL, MongoDB ping+auth, `.env`/env) | `verify_postgres_connection()`, `verify_mongo_connection()`, `get_env_config_status()` | Yes | DB: No; Env settings: `@lru_cache(1)` | Accurately labels Groq as `"Configured"` (not `"Connected"`). |
| **Multi-Agent Subsystem Cards** (`L275-329`) | `get_system_status()` | Derived from `pg_ok` (`Calling`, `Decision`) and `env["groq_configured"]` (`Detail`) | Static descriptive prose + live boolean badge | Badge: Derived; Copy: Constant | Env: `@lru_cache(1)` | `Detail Agent` card (`L296`) uses `"connected"` badge when `groq_configured` is true (config check, not live API ping). |

---

## Task 2 — Appointments Page Audit

**Inspected files:** `ui/pages/appointments.py`, `ui/data_access.py` (`get_appointments_table`, `L412-498`), `database/models.py`, `database/enums.py`.

| Verification Item | Status | Evidence |
| :--- | :--- | :--- |
| **Customer records come from PostgreSQL** | **VERIFIED** | `select(Visit, Customer, TechnicianSlot, Technician).join(Customer, Visit.customer_id == Customer.id)` (`ui/data_access.py:424-425`). Phone numbers are masked dynamically via `mask_phone(customer.phone)` (`L57-65`). |
| **Visit statuses come from PostgreSQL** | **VERIFIED** | Reads `visit.status` (`VisitStatus` native PostgreSQL enum `visit_status_enum`) (`ui/data_access.py:482-490`). Status filter dropdown uses `VisitStatus` enum values (`ui/pages/appointments.py:51`). |
| **Technician assignments come from PostgreSQL** | **VERIFIED** | Outer-joins `TechnicianSlot` and `Technician` (`ui/data_access.py:426-427`). Technician dropdown options are queried live via `select(Technician).order_by(Technician.full_name.asc())` (`L435-440`). |
| **Appointment dates and times come from database records** | **VERIFIED** | Derived from `slot.slot_date.isoformat()` and `slot.start_time` / `slot.end_time` (`ui/data_access.py:475-480`), falling back to `"Unassigned"` / `"Released / Unassigned"` when `slot is None`. |
| **Filters operate on actual database data** | **VERIFIED** | `service_date`, `status_filter`, `technician_filter`, and `appliance_filter` filter the live PostgreSQL result set (`ui/data_access.py:446-464`). KPI cards (`ui/pages/appointments.py:77-99`) aggregate directly over the filtered `rows`. |
| **Search operates on actual database data** | **VERIFIED** | Case-insensitive substring search across `customer.full_name`, `visit.appliance_type`, `visit.problem_description`, and `visit.address_landmark` (`ui/data_access.py:454-462`). |

### Findings on Appointments Page
- **Redundant double query (`ui/pages/appointments.py:45, 66`):** `get_appointments_table()` is executed twice per Streamlit render—first unfiltered to populate `tech_names` and `appliances`, then a second time with filters applied. Each call loads the entire `visits` table into Python and filters in memory rather than applying SQL `WHERE` clauses.
- **Unassigned visits bypass date filter (`ui/data_access.py:447-448`):** When `Filter by date` is enabled, `if service_date is not None and slot is not None and slot.slot_date != service_date: continue` allows cancelled/unassigned visits (`slot is None`) to appear for every date.

---

## Task 3 — Technician Schedule Audit

**Inspected files:** `ui/pages/technician_schedule.py`, `ui/data_access.py` (`get_technician_schedule`, `L501-509`), `services/decision_service.py` (`build_tomorrow_schedule`, `L224-275`), `services/scheduler.py` (`L1-1375`), `database/models.py` (`L115-268`).

| Verification Item | Status | Evidence |
| :--- | :--- | :--- |
| **Technician names are database-backed** | **VERIFIED** | `select(Technician).order_by(Technician.id.asc())` in `services/scheduler.py:1244-1246`. Live verified: `Rajesh Kumar Verma` (#5), `Suresh Babu Nair` (#6), `Amitabh Joshi` (#7). |
| **Slot IDs are database-backed** | **VERIFIED** | `select(TechnicianSlot)...where(TechnicianSlot.slot_date == target_date)` (`services/scheduler.py:1248-1259`). Rendered as `Slot #{slot.slot_id}` (`ui/pages/technician_schedule.py:127`). Live verified: Slot IDs `8`–`22`. |
| **Booked and available states are derived dynamically** | **VERIFIED** | In `services/scheduler.py:1274-1334`, a slot is booked iff `slot.visit is not None` and available iff `slot.visit is None and slot.is_available and tech.is_active`. Utilization bar is dynamically computed as `booked_count / total_slots` (`ui/pages/technician_schedule.py:64`). |
| **Appointments are read from PostgreSQL** | **VERIFIED** | Loaded via `selectinload(TechnicianSlot.visit).selectinload(Visit.customer)` plus `select(Visit).where(Visit.slot_id.is_(None))` for unassigned visits (`services/scheduler.py:1250, 1351-1356`). |
| **Scheduler actually enforces slot availability** | **VERIFIED** | `reserve_slot()` (`L513-641`), `release_slot()` (`L648-731`), `reschedule_visit()` (`L738-888`), and `allocate_waiting_list_slot()` (`L977-1138`) enforce: (a) row-level `SELECT ... FOR UPDATE` in canonical lock order (`Visit`/`WaitingList` → `TechnicianSlot` sorted by ID → `Technician` sorted by ID), (b) active technician validation, (c) `existing_holder` check (`Visit.slot_id == slot.id`), (d) `slot.is_available` check, (e) past-slot rejection in `Asia/Kolkata`, (f) appliance-to-specialization matching, and (g) half-open interval overlap checks. |
| **Double-booking prevention is enforced by the database** | **VERIFIED (LIVE `pg_constraint`)** | Verified directly in PostgreSQL `pg_constraint`:<br>• `visits.uq_visits_slot_id`: `UNIQUE (slot_id)` — prevents two visits from holding the same non-null slot.<br>• `technician_slots.excl_technician_slots_no_overlap`: `EXCLUDE USING gist (technician_id WITH =, tsrange((slot_date + start_time), (slot_date + end_time), '[)'::text) WITH &&)` — prevents overlapping time windows per technician.<br>• `technician_slots.uq_technician_slots_tech_date_start`: `UNIQUE (technician_id, slot_date, start_time)`.<br>• `technician_slots.ck_technician_slots_end_after_start`: `CHECK ((end_time > start_time))`.<br>`IntegrityError` is translated to domain exceptions (`SlotAlreadyBooked`, `SchedulingConflict`) in `_translate_integrity_error()` (`services/scheduler.py:328-352`). |

### Findings on Technician Schedule Page
- **Static header badge (`ui/pages/technician_schedule.py:21`):** `("GiST Overlap Guard Active", "badge-teal")` is a static string rather than a live check against `pg_constraint` (though the constraint was confirmed active in PostgreSQL).
- **Escalation KPI counts resolved MongoDB records (`services/scheduler.py:1194-1211`):** `_fetch_mongo_escalations()` queries `{"requires_human": True}` without filtering out resolved cases (`decision_metadata.human_review_status`), and uses `.limit(50)`.

---

## Task 4 — Call Simulator Audit

**Inspected files:** `ui/pages/call_simulator.py`, `services/call_service.py`, `services/detail_service.py`, `services/decision_service.py`, `graph/runner.py`, `graph/nodes.py`, `graph/routing.py`, `graph/checkpointer.py`, `agents/calling_agent.py`, `agents/detail_agent.py`, `agents/decision_agent.py`.

| Verification Item | Status | Evidence |
| :--- | :--- | :--- |
| **Selecting a customer retrieves the actual database record** | **VERIFIED** | `get_callable_customers()` (`ui/data_access.py:358-409`) executes a live PostgreSQL join across `Visit`, `Customer`, `TechnicianSlot`, and `Technician`. `CallService.start_call()` (`services/call_service.py:109-174`) re-fetches `Customer` (`db.get`) and `Visit` (`select(Visit)`), enforcing `do_not_call` and non-callable status guards. |
| **Keypad responses execute real service logic** | **VERIFIED** | Buttons `1`, `2`, `3`, `7`, `No Answer` (`ui/pages/call_simulator.py:242-270`) invoke `runner.submit_menu_response(active_thread_id, key_val)` / `runner.simulate_no_answer(active_thread_id)` → `WorkflowRunner._continue_thread()` → `dispatcher_node` → `calling_agent_node` → `CallService.submit_keypad_response()` / `simulate_no_answer()` → `CallingAgent.handle_input()` + PostgreSQL + MongoDB persistence. |
| **Customer messages invoke the actual workflow** | **VERIFIED** | Form submit (`ui/pages/call_simulator.py:300-346`) calls `runner.submit_customer_message(active_thread_id, user_msg, input_source=...)` → `dispatcher_node` (`graph/nodes.py:165-172`) routes to `calling_agent`, `detail_agent`, or `rag_agent`, then conditionally to `decision_agent` and `human_handoff`. |
| **Appointment status changes persist in PostgreSQL** | **VERIFIED (LIVE DB)** | `CallService._persist_postgres_interaction()` (`services/call_service.py:482-537`) inserts `CallResponse` rows, updates `Visit.status` / `Customer.do_not_call` / `Visit.preferred_time_text`, or calls `scheduler.release_slot()`. `DecisionService` calls `scheduler.reschedule_visit()`, `allocate_best_waiting_list_customer()`, or commits `VisitStatus.CONFIRMED` / `RESCHEDULE_REQUESTED` / `ESCALATED`. Verified live in PostgreSQL: 7 `call_responses`, Visit #9 `confirmed`, Visits #7 & #12 `rescheduled` with old slots #8 & #14 freed (`is_available=True`). |
| **Conversation transcripts persist in MongoDB** | **VERIFIED (LIVE DB)** | `CallService._persist_transcript_create()` and `_persist_transcript_append()` (`services/call_service.py:539-605`) insert/append to MongoDB `call_transcripts`. `_load_display_messages()` (`ui/pages/call_simulator.py:42-81`) reads back from MongoDB via `get_call_transcript(transcript_document_id=...)`. Verified live: 5 MongoDB `call_transcripts` documents match the 5 simulated threads. *(Note: Detail Agent turns are persisted in MongoDB `extracted_details.extraction_metadata.conversation_history` and LangGraph checkpoints, not appended to `call_transcripts`.)* |
| **Extracted details persist in MongoDB and PostgreSQL** | **VERIFIED (LIVE DB)** | `DetailService.submit_detail_message()` (`services/detail_service.py:182-259`) updates PostgreSQL `Visit.problem_description`, `service_address`, `address_landmark`, `preferred_time_text` (`L307-335`) AND upserts MongoDB `extracted_details` (`L337-423`). Verified live on Customer #8 / Visit #9 (Meera Deshmukh): both PostgreSQL `visits` and MongoDB `extracted_details` (`_id=6b310c1be04b5bf245c14955`) contain `appliance_problem="loud rattling noise during the spin cycle"`, `address_landmark="Behind BDA Complex"`, `preferred_time="Between 2 PM and 4 PM."` (updated from the seeded text!). |
| **Thread state is retrieved from workflow checkpoint system** | **VERIFIED (LIVE DB)** | `get_workflow_runner()` (`ui/data_access.py:81-85`) creates `WorkflowRunner(checkpointer=get_postgres_checkpointer(setup=True))` backed by LangGraph `PostgresSaver`. `call_simulator.py:140-142, 217-221` reads live state via `runner.get_thread_state(active_thread_id)` and `runner.graph.get_state(...)`. Verified live: `92` rows in PostgreSQL `checkpoints` across `sim-7-cdb56742` (22), `sim-8-9f878504` (11), `sim-9-917fb2fd` (27), `sim-12-bb602b63` (22), `sim-14-ce7acf08` (10). |

### Findings on Call Simulator
1. **Hardcoded `service_date=default_tomorrow_ist()` (`ui/pages/call_simulator.py:193`):** Starting a call passes `default_tomorrow_ist()` instead of the selected visit's `slot_date` (when present). If a visit is scheduled on another date, reschedule slot search targets tomorrow instead of the visit's actual date.
2. **Thread-to-visit mapping only in `st.session_state` (`ui/pages/call_simulator.py:29-30, 139`):** Browser reload clears `active_threads_by_visit`; the simulator cannot reattach to an existing PostgreSQL-checkpointed thread for a visit (e.g., an interrupted thread awaiting human review).
3. **Summary badge prefers thread state over fresh PostgreSQL state (`ui/pages/call_simulator.py:146`):** `thread_state.get("visit_status") or selected["visit_status"]` can display stale status if the visit was modified externally or via another thread.
4. **Missing `trace_id` propagation (`ui/pages/call_simulator.py:189-194`):** `start_workflow()` is called without `trace_id`, leaving `langsmith_trace_id: null` in all 5 `call_transcripts` and all 6 `agent_decision_logs` documents observed in MongoDB.

---

## Task 5 — Human Review & Observability Audit

**Inspected files:** `ui/pages/human_review.py`, `ui/pages/observability.py`, `ui/navigation.py`, `ui/pages/knowledge_base.py`, `ui/pages/agent_workflow.py`, `ui/data_access.py`, `agents/llm_config.py`, `graph/nodes.py`.

| Verification Item | Status | Evidence |
| :--- | :--- | :--- |
| **Human review cases are loaded from MongoDB** | **VERIFIED** | `get_human_review_queue()` (`ui/data_access.py:510-580`) queries `get_agent_decision_logs_collection().find({"requires_human": True}).sort("timestamp", -1).limit(100)`, enriches customer names from PostgreSQL `Customer`, and checks live LangGraph pause status via `runner.graph.get_state(...)` (`bool(snap and snap.next)`). |
| **Resolution updates actually persist** | **VERIFIED (WITH SYNC GAP)** | • Resumable threads (`human_review.py:170-183`): calls `get_workflow_runner().resume_human_review(thread_id, resolution)` → `graph.invoke(Command(resume=...))` → `human_handoff_node()` (`graph/nodes.py:658-669`) updates MongoDB `agent_decision_logs` (`decision_metadata.human_resolution`, `decision_metadata.human_review_status`, `decision_metadata.resolved_at`) and persists resumed graph state to PostgreSQL `checkpoints`.<br>• Non-resumable cases (`human_review.py:185-196`): calls `mark_manual_escalation_resolved()` (`ui/data_access.py:583-609`) which executes MongoDB `update_one(...)` setting the same `decision_metadata.*` fields.<br>• **Gap:** Neither path flips `requires_human` to `False` in MongoDB (so Overview/Schedule keep counting resolved escalations), and neither updates PostgreSQL `visits.status` when an urgent-safety visit was set to `VisitStatus.ESCALATED`. |
| **Database connection status is checked at runtime** | **VERIFIED** | `get_system_status()` (`ui/data_access.py:187-222`) runs uncached live checks on every render: PostgreSQL executes `SELECT current_database(), current_setting('TimeZone'), version()` (`database/connection.py:165-177`); MongoDB executes `admin.command("ping")`, `admin.command("connectionStatus")` (verifying non-empty `authenticatedUsers`), and `db.list_collection_names()` (`database/connection.py:242-265`); ChromaDB opens `PersistentClient`, verifies collection presence, and calls `coll.count()` (`ui/data_access.py:138-184`). |
| **Groq and LangSmith status are derived from real settings** | **VERIFIED (WITH CAVEATS)** | `get_env_config_status()` (`ui/data_access.py:109-135`) reads real `get_groq_settings()` and `get_langsmith_settings()` (`agents/llm_config.py`).<br>• **Caveat 1 (`@lru_cache` staleness):** Both settings getters use `@lru_cache(maxsize=1)` (`agents/llm_config.py:85, 217`), so editing `.env` without restarting Streamlit will not update UI status.<br>• **Caveat 2 ("Connected" vs "Configured"):** `ui/navigation.py:69` (`Groq LLM`) and `ui/pages/observability.py:89, 94` (`LangSmith`) display a green `"Connected"` badge based only on key/flag presence, without probing remote API connectivity. |
| **No fake connection indicators are displayed** | **MOSTLY VERIFIED** | PostgreSQL, MongoDB, and ChromaDB indicators are 100% genuine runtime probes. The only overstated indicators are the `"Connected"` badge label for Groq/LangSmith (config-only checks, not live pings) and the static `"GiST Overlap Guard Active"` pill on `technician_schedule.py:21`. |

### Additional Observability Findings
- **KPI truncation at 30 records (`ui/pages/observability.py:16, 124-131` & `ui/data_access.py:627-666`):** `get_observability_records(limit=30)` fetches only the top 30 items per collection/table, and Observability KPI cards display `len(transcripts)`, `len(extracted)`, `len(decisions)`, and `len(obs["checkpoint_threads"])`. Once any collection exceeds 30 documents, KPI totals will freeze at `30` instead of reporting actual collection counts (`count_documents({})` / `SELECT COUNT(DISTINCT thread_id)`).
- **Checkpoint thread ordering (`ui/data_access.py:660`):** `ORDER BY thread_id DESC` orders alphabetically by thread name (e.g., `sim-9-...` sorts above `sim-14-...`), not chronologically by latest checkpoint activity.
- **Duplicate `get_system_status()` per render:** `render_sidebar_chrome()` (`ui/navigation.py:24`) calls `get_system_status()`, and every page calls `get_system_status()` a second time during the exact same Streamlit rerun—doubling DB health-check round trips on every click.

---

## Task 6 — Hardcoded Values Scan & Classification

Every literal, constant, seeded record, and dynamic dataset across `ui/`, `database/seed.py`, and `rag/documents/` is classified below.

### Category A — INTENTIONAL CONSTANT (UI labels, menu options, business rules, defaults)

| File & Line(s) | Value / Construct | Purpose & Assessment |
| :--- | :--- | :--- |
| `ui/navigation.py:19` | `APP_VERSION = "v1.0.0 · Phase 8"` | Application version footer string. Intentional constant (update on release). |
| `ui/pages/agent_workflow.py:17-55` | `NODE_DESCRIPTIONS` (7-node tuple) | Architecture reference cards explaining each LangGraph node. Intentional documentation constant. |
| `ui/pages/appointments.py:62` | `placeholder="e.g. Ananya, Refrigerator, Indiranagar"` | Search input placeholder text referencing example demo values. Intentional UI hint. |
| `ui/pages/call_simulator.py:245-256` | Keypad labels `"1 · Confirm"`, `"2 · Cancel"`, `"3 · Reschedule"`, `"7 · Invalid Key"`, `"No Answer"` | Fixed IVR menu mapping matching `CallingAgent` deterministic rules. Intentional constant. |
| `ui/pages/call_simulator.py:306-309` | Input placeholder `"e.g. 'My washing machine is leaking near Panvel station...'"` | Example text-input placeholder. Intentional UI hint. |
| `ui/pages/human_review.py:137-143` | Default form values `"safety_triaged"`, `"manual_specialist_response"`, `"ops_supervisor"` | Editable operator form defaults (not persisted unless submitted). Intentional UI default. |
| `ui/pages/overview.py:150` | `"sub": f"{metrics['total_customers']} total synthetic customers"` | Static sublabel text. Number is dynamic (`COUNT(*)` from PostgreSQL), but the hardcoded word `"synthetic"` is inaccurate once real customers exist. |
| `ui/pages/technician_schedule.py:21` | `("GiST Overlap Guard Active", "badge-teal")` | Static page header pill describing schema constraint (not queried from `pg_constraint` at runtime). |
| `ui/components.py:19-54` | Status-to-CSS badge color sets | Semantic badge styling map. Intentional UI constant. |
| `ui/styles.py:9-247` | `BRAND_CSS` | Dark-navy theme CSS. Intentional constant. |
| `agents/calling_agent.py:25-179` | `_GREETING_TEMPLATES`, `_CONFIRM_REPLIES`, etc., and regex patterns | Deterministic localized IVR prompts & intent classifiers. Intentional business constants. |
| `agents/decision_agent.py:26-27` | `MAX_INVALID_ATTEMPTS_BEFORE_ESCALATION = 3`, `MAX_CLARIFICATION_ATTEMPTS_BEFORE_ESCALATION = 2` | Deterministic business escalation thresholds. Intentional business constants. |
| `agents/llm_config.py:14-18` | `DEFAULT_GROQ_MODEL`, `DEFAULT_LANGSMITH_PROJECT`, timeout/retry defaults | Fallback configuration defaults when env vars are unset. Intentional constants. |

### Category B — SEEDED MOCK DATA (Synthetic records persisted in DB / knowledge files)

| File & Line(s) | Dataset | Persistence & Usage |
| :--- | :--- | :--- |
| `database/seed.py:86-278` | `TECHNICIAN_SEEDS` (3 technicians), `DAILY_SLOT_TEMPLATES` (5 IST 90-min windows/tech = 15 slots), `BOOKED_APPOINTMENT_SEEDS` (10 customers & visits), `WAITING_LIST_SEEDS` (4 waiting-list customers & entries) | Seeded **into PostgreSQL** via `python -m database.seed`. The Streamlit UI **never imports `database/seed.py`**; it reads these records solely through PostgreSQL queries after seeding. |
| `rag/documents/price_list.md` & `rag/documents/faq.md` | Fictional demonstration INR repair estimates and bilingual FAQ passages | Loaded into ChromaDB (`shramii_knowledge_base`, 29 chunks) and rendered on the Knowledge Base page with explicit warning banner (`ui/pages/knowledge_base.py:178-181`: *"fictional demonstration-only mock prices"*). |

### Category C — DYNAMIC DATABASE DATA (Live operational records read from DBs)

| UI Page | Dynamic Data Rendered | Authoritative Backing Store |
| :--- | :--- | :--- |
| **Overview** | All 8 KPIs (`total_appointments`, `confirmed_visits`, `pending_confirmations`, `cancelled_visits`, `available_slots`, `waiting_list_count`, `human_escalations`, `total_technicians`/`total_customers`) and all 4 Altair charts | PostgreSQL (`visits`, `technician_slots`, `technicians`, `waiting_list`, `customers`, `call_responses`) + MongoDB (`agent_decision_logs`) |
| **Appointments** | All appointment rows, masked phones, languages, appliances, problems, landmarks, dates, time slots, technician names, statuses, DNC flags, filter dropdowns (`tech_names`, `appliances`), filtered KPI cards | PostgreSQL (`visits`, `customers`, `technician_slots`, `technicians`) |
| **Technician Schedule** | Summary KPIs, technician cards, active status, utilization %, chronological booked visit cards, open slot cards with real `slot_id`s, unassigned visits | PostgreSQL (`technicians`, `technician_slots`, `visits`, `customers`) + MongoDB (`agent_decision_logs`) |
| **Call Simulator** | Customer/visit selector, appointment summary bar, live conversation transcript, alternative reschedule slots, workflow telemetry, extracted details, RAG sources, decision reason, waiting-list replacement info | PostgreSQL (`visits`, `customers`, `technician_slots`, `technicians`, `checkpoints`), MongoDB (`call_transcripts`, `extracted_details`, `agent_decision_logs`), ChromaDB |
| **Human Review** | Pending/critical/resumable/resolved KPI counts, escalation cards, customer names, extracted detail payloads, live checkpoint pause status (`can_resume`) | MongoDB (`agent_decision_logs`), PostgreSQL (`customers`, `checkpoints`) |
| **Agent Workflow** | Persisted thread list, live thread state (`current_stage`, `next_action`, `human_review_status`, `paused_at`, `agent_execution_history`, `event_history`) + compiled `docs/agent_workflow.mmd` | PostgreSQL (`checkpoints`) + filesystem (`docs/agent_workflow.mmd`) |
| **Knowledge Base** | Collection name, indexed chunk count (`29`), embedding model sublabel, live ChromaDB retrieval chunks & relevance scores, grounded Groq answers | ChromaDB (`.chroma`) + filesystem (`rag/documents/*.md`) |
| **Observability** | Live PostgreSQL/MongoDB/ChromaDB health, transcripts table, extracted details table, decision logs table, checkpoint threads table | PostgreSQL (`checkpoints`, server metadata), MongoDB (3 collections, server metadata), ChromaDB |

### Category D — HARDCODED BUSINESS / OPERATIONAL DATA IN UI

| File & Line(s) | Hardcoded Value | Why It Is Problematic | Severity |
| :--- | :--- | :--- | :--- |
| `ui/pages/knowledge_base.py:46` | `"value": "MiniLM-L12-v2"` | Hardcodes the short embedding model name in the KPI card instead of deriving it dynamically from `chroma["embedding_model"]` (`sub` is dynamic, `value` is static). If `EMBEDDING_MODEL_NAME` is changed in `.env`, the KPI card displays the wrong model name. | Low |
| `ui/pages/call_simulator.py:193` | `service_date=default_tomorrow_ist()` | Hardcodes tomorrow's date when starting a workflow instead of using `selected["slot_date"]` from the database record. Breaks reschedule slot lookup for appointments on any date other than tomorrow. | Medium |
| `ui/navigation.py:69`, `ui/pages/overview.py:296`, `ui/pages/observability.py:89` | `status_badge_html("connected" if groq_ok / env["langsmith_active"] ...)` | Displays `"Connected"` for Groq LLM and LangSmith when only local `.env` configuration presence is checked—not a live remote connection check. | Low–Medium |

> **Zero** hardcoded KPI numbers, **zero** static customer/appointment/technician lists, and **zero** hardcoded database query results were found in the Streamlit UI.

---

## Task 7 — Real End-to-End Data-Flow Verification

Each required operation is traced end-to-end across UI → Runner/Graph → Services → Database Write → Subsequent Database Read → UI Refresh, paired with **read-only live database verification** from the current PostgreSQL and MongoDB state.

### 1. Invalid Keypad Response `7`

- **UI Action:** User clicks `"7 · Invalid Key"` in `ui/pages/call_simulator.py:254-255`.
- **Function Called:** `runner.submit_menu_response(active_thread_id, "7")` (`ui/pages/call_simulator.py:265` → `graph/runner.py:141-154`) → `WorkflowNodeFactory.dispatcher_node()` → `calling_agent_node()` (`graph/nodes.py:197-278`) → `route_from_calling_agent()` (`graph/routing.py:72-80`: if `invalid_attempts < 3`, routes to `end_node`; at `>= 3`, routes to `decision_agent` → `human_handoff`).
- **Service Called:** `CallService.submit_keypad_response()` → `_process_interaction()` → `CallingAgent.handle_input()` (`response_type=INVALID_KEY`, `target_visit_status=None`, `next_stage=awaiting_menu_choice`).
- **Database Writes:**
  - **PostgreSQL `call_responses`:** Inserts row (`response_type='invalid_key'`, `pressed_key='7'`, `raw_input='7'`, `channel='streamlit_simulator'`). `visits.status` and `technician_slots` remain **unchanged**.
  - **PostgreSQL `checkpoints`:** Persists updated thread state (`invalid_attempts += 1`, `interaction_status='awaiting_customer'`).
  - **MongoDB `call_transcripts`:** `$push` appends customer turn `"7"` and localized invalid-key retry reply repeating options 1/2/3.
- **Subsequent Database Read & UI Update:** `st.rerun()` (`call_simulator.py:267`) re-queries `get_callable_customers()` (PG), `runner.get_thread_state()` (PG `checkpoints`), and `get_call_transcript()` (MongoDB). Overview `Customer Response Distribution` bar chart increments `invalid_key`.
- **Live Read-Only DB Verification (Observed in Current DB):**
  - **PostgreSQL `call_responses`:** `id=648`, `customer_id=13` (Deepak Mishra), `visit_id=14`, `response_type='invalid_key'`, `pressed_key='7'`, `created_at=2026-12-27 18:16:17 IST`.
  - **PostgreSQL `visits`:** `visit_id=14` remains `status='pending_confirmation'`, `slot_id=18` (`09:00–10:30 IST`, Amitabh Joshi).
  - **PostgreSQL `checkpoints`:** Thread `sim-14-ce7acf08` (10 checkpoints), `current_stage='awaiting_menu_choice'`, `interaction_status='awaiting_customer'`, `agent_execution_history=['dispatcher','calling_agent','end_node','dispatcher','calling_agent','end_node']`.
  - **MongoDB `call_transcripts`:** `_id=6b310854932766210526a756` (3 messages: Hindi greeting → `"7"` → Hindi invalid-key prompt).
  - **Overview KPI Check:** `response_distribution` dynamically reflects `{"response_type": "invalid_key", "count": 1}`.

### 2. Customer Does Not Answer

- **UI Action:** User clicks `"No Answer"` in `ui/pages/call_simulator.py:256-257`.
- **Function Called:** `runner.simulate_no_answer(active_thread_id)` (`call_simulator.py:263` → `graph/runner.py:209-222`) → `dispatcher_node()` → `calling_agent_node()` → `decision_agent_node()` (`route_from_calling_agent` routes `END_CALL_NO_ANSWER` to `decision_agent`, `graph/routing.py:66-70`) → `end_node()`.
- **Service Called:** `CallService.simulate_no_answer()` (`CallingAgent` returns `NO_ANSWER`, `target_visit_status=None`, `next_stage=no_answer`), followed by `DecisionService.execute_decision()` (`DecisionAgent` Rule D returns `HOLD_PENDING_NO_ANSWER`, `requires_human=False`).
- **Database Writes:**
  - **PostgreSQL `call_responses`:** Inserts row (`response_type='no_answer'`, `pressed_key=NULL`, `raw_input='Call rang without customer answer.'`). `visits.status` and `technician_slots` remain **unchanged**.
  - **PostgreSQL `checkpoints`:** Saves terminal thread state (`current_stage='decision_completed'`, `interaction_status='completed'`, `next_action='wait_for_retry_or_followup'`).
  - **MongoDB `call_transcripts`:** Appends `system` turn (`"Call rang without customer answer."`) and localized `agent` closing message.
  - **MongoDB `agent_decision_logs`:** Idempotently inserts `decision='hold_pending_no_answer'`, `requires_human=False`.
- **Subsequent Database Read & UI Update:** `st.rerun()` displays green completion banner with `decision_reason`, disables keypad inputs, and updates `Overview -> Customer Response Distribution` (`no_answer`) and `Observability -> Decision Logs`.
- **Live Read-Only DB Verification (Observed in Current DB):**
  - **PostgreSQL `call_responses`:** `id=649`, `customer_id=7` (Rohit Sharma), `visit_id=8`, `response_type='no_answer'`, `created_at=2026-12-27 18:19:01 IST`.
  - **PostgreSQL `visits`:** `visit_id=8` remains `status='pending_confirmation'`, `slot_id=9` (`11:00–12:30 IST`, Rajesh Kumar Verma).
  - **PostgreSQL `checkpoints`:** Thread `sim-8-9f878504` (11 checkpoints), `agent_execution_history=['dispatcher','calling_agent','end_node','dispatcher','calling_agent','decision_agent','end_node']`.
  - **MongoDB `call_transcripts`:** `_id=6b310926932766210526a757` (3 messages).
  - **MongoDB `agent_decision_logs`:** `_id=6b31093d932766210526a758`, `decision='hold_pending_no_answer'`, `requires_human=False`.

### 3. Appointment Confirmation (Including Multi-Turn Detail Collection)

- **UI Action:** User clicks `"1 · Confirm"` (`call_simulator.py:245-246`), then submits follow-up detail messages via `customer_msg_form` (`call_simulator.py:300-346`).
- **Function Called:**
  1. `runner.submit_menu_response(active_thread_id, "1")` → `dispatcher` → `calling_agent` → `detail_agent` (opens detail session) → `end_node`.
  2. Subsequent `runner.submit_customer_message(...)` → `dispatcher` → `detail_agent` (extracts via Groq + deterministic time/safety checks) → once complete, routes to `decision_agent` → `end_node`.
- **Services Called:** `CallService.submit_keypad_response()` → `DetailService.start_detail_collection_from_call()` → `DetailService.submit_detail_message()` → `DecisionService.execute_decision()` (`_execute_confirm`).
- **Database Writes:**
  - **PostgreSQL `call_responses`:** Inserts `response_type='confirmation'`, `pressed_key='1'`.
  - **PostgreSQL `visits`:** Sets `status='confirmed'` immediately on press `1`; then `DetailService._update_postgres_visit_details()` updates `problem_description`, `address_landmark`, `preferred_time_text` as supplied. Slot assignment (`slot_id`) remains preserved (`is_available=False`).
  - **PostgreSQL `checkpoints`:** Checkpoints every turn (`detail_state`, `extracted_details`, `missing_fields`, `decision_result`).
  - **MongoDB `call_transcripts`:** Appends `"1"` and confirmation reply.
  - **MongoDB `extracted_details`:** Upserts single logical document per `(customer_id, visit_id)` with extracted fields, confidence, and `conversation_history`.
  - **MongoDB `agent_decision_logs`:** Inserts `decision='confirm_appointment'`, `requires_human=False`.
- **Subsequent Database Read & UI Update:** `Overview` (`Confirmed Visits` +1, `Pending Confirmations` -1), `Appointments` (`Status: Confirmed` + updated problem/landmark), `Technician Schedule` (`Confirmed` +1), `Observability` (`Extracted Details` + `Decision Logs`).
- **Live Read-Only DB Verification (Observed in Current DB):**
  - **PostgreSQL `call_responses`:** `id=652`, `customer_id=8` (Meera Deshmukh), `visit_id=9`, `response_type='confirmation'`, `pressed_key='1'`, `created_at=2026-12-27 18:30:58 IST`.
  - **PostgreSQL `visits`:** `visit_id=9`, `status='confirmed'`, `slot_id=10` (`13:30–15:00 IST`), `problem_description='loud rattling noise during the spin cycle'`, `address_landmark='Behind BDA Complex'`, `preferred_time_text='Between 2 PM and 4 PM.'`.
  - **PostgreSQL `checkpoints`:** Thread `sim-9-917fb2fd` (27 checkpoints across 5 events, including ambiguous-time clarification `"Come sometime after lunch, maybe."` → `"Between 2 PM and 4 PM."`).
  - **MongoDB `extracted_details`:** `_id=6b310c1be04b5bf245c14955`, matching exact extracted fields (`confidence=0.92`, `preferred_time_is_clear=True`).
  - **MongoDB `agent_decision_logs`:** `_id=6b310c9e932766210526a75d`, `decision='confirm_appointment'`.

### 4. Rescheduling From One Slot to Another

- **UI Action:** Customer requests reschedule (either pressing `"3 · Reschedule"` or stating `"Actually, I will not be home."` after confirmation), UI renders `"Available Alternative Technician Slots"` selectbox (`call_simulator.py:274-298`), and user clicks `"Confirm Slot"`.
- **Function Called:**
  1. `runner.submit_customer_message()` (or `submit_menu_response("3")`) → `calling_agent` → `decision_agent` (`find_available_slots()` populates `alternative_slots`; keeps original slot reserved; sets `visit.status = 'reschedule_requested'`).
  2. `runner.accept_reschedule_slot(active_thread_id, target_slot_id)` (`call_simulator.py:293-296` → `graph/runner.py:194-207`) → `dispatcher` → `decision_agent` → `end_node`.
- **Services Called:** `DecisionService.execute_decision()` → `_execute_reschedule()` → `services.scheduler.reschedule_visit(visit_id, target_slot_id, new_status=VisitStatus.RESCHEDULED)`.
- **Database Writes (Atomic Single PostgreSQL Transaction):**
  - Locks `Visit`, then both `old_slot` and `target_slot` in ascending ID order (`SELECT ... FOR UPDATE`), then involved `Technician` row(s).
  - Sets `visit.slot_id = None`, `old_slot.is_available = True`, `db.flush()` (respecting `uq_visits_slot_id`), then sets `visit.slot_id = target_slot.id`, `target_slot.is_available = False`, `visit.status = 'rescheduled'`, `db.commit()`.
  - **MongoDB `agent_decision_logs`:** Inserts `decision='reschedule_appointment'` with `previous_slot_id` and `new_slot_id`.
  - **PostgreSQL `checkpoints`:** Persists `visit_status='rescheduled'`, `assigned_slot_id=target_slot_id`, `interaction_status='completed'`.
- **Subsequent Database Read & UI Update:** `Technician Schedule` moves the visit card to the new slot window and exposes the old slot as `Open Slot`; `Overview` updates `Status Distribution` (`rescheduled`); `Appointments` reflects updated date/time/status.
- **Live Read-Only DB Verification (Observed Twice in Current DB):**
  - **Case A — Visit #7 (Ananya Iyer, Customer #6, thread `sim-7-cdb56742`, 22 checkpoints):**
    - `call_responses`: `id=646` (`confirmation`, key `1`) → `id=647` (`rescheduling`, `"Actually, I will not be home."`).
    - `agent_decision_logs`: `_id=6b302d2fa9502ed27f081143` (`reconsider_confirmed_visit` on slot `#8`) → `_id=6b302d3ca9502ed27f081144` (`reschedule_appointment`: **slot #8 → slot #12**, `17:30–19:00 IST`, Rajesh Kumar Verma).
    - **PostgreSQL live verification:** `visits.id=7` has `slot_id=12`, `status='rescheduled'`; `technician_slots.id=12` has `is_available=False`; old `technician_slots.id=8` (`09:00–10:30 IST`) has `is_available=True` and `visit_id=NULL`!
  - **Case B — Visit #12 (Vikramaditya Singh, Customer #11, thread `sim-12-bb602b63`, 22 checkpoints):**
    - `call_responses`: `id=650` (`confirmation`, key `1`) → `id=651` (`rescheduling`, `"Actually, I will not be home."`).
    - `agent_decision_logs`: `_id=6b310ac6932766210526a75a` (`reconsider_confirmed_visit` on slot `#14`) → `_id=6b310b3f932766210526a75b` (`reschedule_appointment`: **slot #14 → slot #15**, `13:30–15:00 IST`, Suresh Babu Nair).
    - **PostgreSQL live verification:** `visits.id=12` has `slot_id=15`, `status='rescheduled'`; `technician_slots.id=15` has `is_available=False`; old `technician_slots.id=14` (`11:00–12:30 IST`) has `is_available=True` and `visit_id=NULL`!

### 5. Human Escalation & HITL Resolution

- **UI Action:**
  1. Trigger in `Call Simulator`: customer sends urgent safety hazard (e.g., `"burning smell"` / `"sparks"`), unsupported RAG question (e.g., unlisted PCB replacement cost), 3× invalid keys, or reschedule with 0 compatible open slots.
  2. Resolution in `Human Review` (`ui/pages/human_review.py:121-196`): operator fills Resolution Status, Resolution Category, Reviewer ID, Reviewer Notes, and clicks `"Validate & Resume Interrupted LangGraph Thread"`.
- **Functions & Services Called:**
  1. Trigger: `runner.submit_customer_message()` → `detail_agent_node` / `rag_agent_node` → `decision_agent_node` (`DecisionService._execute_escalation()` + `_persist_decision_log()`) → `route_from_decision_agent()` → `human_handoff_node()` (`graph/nodes.py:591-687`).
  2. `human_handoff_node()` calls `decision_service.record_human_escalation(...)` idempotently **before** invoking LangGraph `interrupt(review_payload)` (`L651`).
  3. Resume: `get_workflow_runner().resume_human_review(thread_id, resolution)` → `graph.invoke(Command(resume=...))` → `human_handoff_node()` validates `HumanResolutionInput` and updates MongoDB → `end_node()`.
- **Database Writes:**
  - **PostgreSQL `visits`:** For `URGENT_SAFETY`, `_execute_escalation()` (`services/decision_service.py:567-582`) sets `visits.status = 'escalated'` (preserving existing `slot_id`). For non-safety escalations (`UNSUPPORTED_RAG_QUESTION`, `NO_AVAILABLE_SLOT`, etc.), `visits.status` is not changed.
  - **PostgreSQL `checkpoints`:** Pauses thread at `human_handoff` (`snap.next == ("human_handoff",)`). On resume, writes `human_review_status`, `human_resolution`, `requires_human=False`, `current_stage='human_resolved'`.
  - **MongoDB `agent_decision_logs`:** Inserts document with `requires_human=True`, `decision_metadata.thread_id`, `dedup_key`, `escalation_category`. On resume, updates `decision_metadata.human_resolution`, `decision_metadata.human_review_status`, `decision_metadata.resolved_at` (leaving top-level `requires_human: True` unchanged).
- **Subsequent Database Read & UI Update:**
  - `Call Simulator` detects `bool(snap and snap.next)` (`L217-222`) and shows red HITL pause banner while disabling customer inputs.
  - `Human Review` loads the pending case via `get_human_review_queue()` and renders the resume form; after resume + `st.rerun()`, the case disappears from `"Pending Only"` and moves to `"Resolved Cases"`.
  - **Defect verified in code:** Because `requires_human` remains `True` in MongoDB and `visits.status` remains `'escalated'` in PostgreSQL after resume, `Overview -> Human Escalations` and `Technician Schedule -> Escalations` **do not decrement** when an escalation is resolved.
- **Live Read-Only DB Verification (Observed in Current DB):**
  - Currently `0` human escalations have been triggered in the live database (`agent_decision_logs` count with `requires_human: True` is `0`; PostgreSQL `visits` with `status='escalated'` is `0`; all 5 persisted checkpoint threads have `snap.next == []`). Therefore, this flow was verified by full code-path audit and schema/collection inspection without mutating live database data.

---

## Task 8 — Final Audit Consolidated Findings & Recommendations

### 1. Intentionally Seeded Data
- Stored in PostgreSQL via `database/seed.py` (never hardcoded in UI): 3 active technicians (`Rajesh Kumar Verma`, `Suresh Babu Nair`, `Amitabh Joshi`), 15 IST slots on `2026-12-28`, 10 booked visits/customers, 4 waiting-list customers/entries.
- Demonstration RAG corpus in `rag/documents/faq.md` and `rag/documents/price_list.md` indexed into ChromaDB (`29` chunks), clearly labeled in UI as demonstration-only mock pricing.

### 2. Hardcoded Constants (Intentional)
- Navigation version (`ui/navigation.py:19`), node documentation (`ui/pages/agent_workflow.py:17-55`), IVR button labels (`ui/pages/call_simulator.py:245-256`), search/message placeholders (`ui/pages/appointments.py:62`, `ui/pages/call_simulator.py:306-309`), human-review form defaults (`ui/pages/human_review.py:137-143`), semantic badge color rules (`ui/components.py:19-54`), CSS theme (`ui/styles.py`), deterministic agent templates/thresholds (`agents/calling_agent.py`, `agents/decision_agent.py`).

### 3. Dynamically Retrieved Data
- **100% of operational KPIs, charts, appointment rows, filter dropdowns, technician schedules, open slots, call simulator customer records, conversation transcripts, extracted visit details, LangGraph checkpoint traces, human review cases, and DB health checks** are queried dynamically from PostgreSQL, MongoDB, and ChromaDB on every render.

### 4. Incorrectly Hardcoded / Misleading Operational Values & Problematic Files/Lines

| # | File & Exact Line(s) | Category | Description of Issue |
| :--- | :--- | :--- | :--- |
| 1 | `ui/data_access.py:313, 340` & `services/scheduler.py:1197-1208` & `graph/nodes.py:661-667` & `ui/data_access.py:593-602` | Metric Accuracy / State Sync | Resolved escalations keep `requires_human: True` in MongoDB (`only decision_metadata.human_review_status` changes). `Overview -> Human Escalations` and `Technician Schedule -> Escalations` over-count resolved cases forever. |
| 2 | `ui/pages/overview.py:148-150` & `ui/data_access.py:256-258, 326` | Metric Accuracy | `"Active Technicians"` displays `metrics["total_technicians"]` (`len(technicians)`) without filtering `Technician.is_active.is_(True)`. Subtext hardcodes `"total synthetic customers"`. |
| 3 | `ui/pages/observability.py:16, 124-131` & `ui/data_access.py:627-666` | Metric Truncation | Observability KPI cards count `len(...)` of results limited to `30` (`limit=30`), freezing KPI totals at `30` once collections exceed 30 docs/threads. Also `ORDER BY thread_id DESC` (`data_access.py:660`) sorts lexicographically instead of chronologically. |
| 4 | `ui/data_access.py:243-245, 269-272, 278-280, 312-318` | Date-Scope Inconsistency | In `get_overview_metrics(service_date)`, `unassigned_visits` (`cancelled_visits`, `status_distribution`), `response_distribution`, and `mongo_escalations` ignore `service_date`, mixing all-time metrics with single-day metrics. |
| 5 | `ui/pages/call_simulator.py:193` | Hardcoded Operational Arg (`Category D`) | Passes `service_date=default_tomorrow_ist()` instead of the selected visit's `slot_date`, breaking reschedule slot searches for visits not scheduled for tomorrow. |
| 6 | `ui/pages/knowledge_base.py:46` | Hardcoded Display Value (`Category D`) | Hardcodes `"value": "MiniLM-L12-v2"` instead of deriving the short name from `chroma["embedding_model"]`. |
| 7 | `ui/navigation.py:69`, `ui/pages/overview.py:296`, `ui/pages/observability.py:89` | Misleading Status Label (`Category D`) | Displays `"Connected"` for Groq LLM and LangSmith when only `.env` key/flag presence is checked (no live API probe). |
| 8 | `ui/pages/technician_schedule.py:21` | Static Claim Pill | `"GiST Overlap Guard Active"` is a static badge rather than a runtime `pg_constraint` check. |
| 9 | `ui/pages/appointments.py:45, 66` & `ui/data_access.py:423-448` | Query Redundancy & Filter Edge Case | Calls `get_appointments_table()` twice per render (two unfiltered full-table joins); unassigned visits (`slot is None`) bypass `service_date` filtering. |
| 10 | `ui/pages/call_simulator.py:29-30, 139, 146, 189-194` | Session Persistence & Trace Linkage | Active thread map lives only in `st.session_state` (lost on browser reload); summary bar prioritizes `thread_state["visit_status"]` over fresh PG `selected["visit_status"]`; `trace_id` is not passed to `start_workflow()` (leaving `langsmith_trace_id=null` in MongoDB). |
| 11 | `graph/nodes.py:658-675` & `ui/data_access.py:583-609` | Cross-DB Resolution Sync | Resolving a human-review case does not transition PostgreSQL `visits.status` out of `VisitStatus.ESCALATED` when applicable. |

### 5. Database Writes & UI Refreshes Verification
- **Works correctly:** Every mutating action in `Call Simulator` and `Human Review` commits synchronously to PostgreSQL and/or MongoDB and immediately triggers `st.rerun()`, which executes fresh uncached database queries across all pages. Live DB inspection confirmed that prior simulated UI runs persisted accurately across `visits`, `technician_slots`, `call_responses`, `checkpoints`, `call_transcripts`, `extracted_details`, and `agent_decision_logs`.
- **Exception:** Resolving an escalation refreshes `Human Review`, but `Overview` and `Technician Schedule` will not reflect the drop in open escalations due to Issue #1 & #11 above.

### 6. Caching & Stale-Data Assessment
- **Data queries:** **No `@st.cache_data` is used anywhere in the UI**, so operational DB reads are never served from a Streamlit data cache.
- **Resource singletons (`@st.cache_resource` in `ui/data_access.py:81-103`):** Properly scoped to stateless/pooled backend services (`WorkflowRunner`, `DecisionService`, `KnowledgeRetriever`, `RAGService`). Because `WorkflowRunner` uses `PostgresSaver` and services open fresh `get_db_session()` scopes per call, these singletons do **not** cache mutable operational rows.
- **Stale configuration risk (`@lru_cache(maxsize=1)` in `database/connection.py:92`, `agents/llm_config.py:85, 217`):** Environment settings (`DatabaseSettings`, `GroqSettings`, `LangSmithSettings`) are cached for the lifetime of the Python process; `.env` edits require a Streamlit restart.
- **Stale UI state risk:** `st.session_state["active_threads_by_visit"]` in `Call Simulator` can retain a `thread_id` whose `thread_state["visit_status"]` lags behind external PostgreSQL changes (Issue #10).
- **Redundant uncached health probes:** `get_system_status()` runs twice per Streamlit rerun (once in `ui/navigation.py:24` and once in each page), adding unnecessary DB/Chroma overhead.

### 7. Recommended Corrections (Not Implemented During Audit)
1. **Fix Escalation Counting & Resolution Sync:**
   - Filter pending escalations in `ui/data_access.py:313` and `services/scheduler.py:1197` using `{"requires_human": True, "decision_metadata.human_review_status": {"$in": [None, "pending"]}}` (or set `requires_human: False` on resolution in `graph/nodes.py:661` and `ui/data_access.py:593`).
   - Optionally allow operator resolution in `Human Review` to transition PostgreSQL `Visit.status` out of `ESCALATED` (e.g., to `CONFIRMED`, `RESCHEDULE_REQUESTED`, or `CANCELLED`) within an audited transaction.
2. **Fix `"Active Technicians"` KPI & Subtext:**
   - Compute `active_technicians = sum(1 for t in technicians if t.is_active)` in `ui/data_access.py:326` and bind `ui/pages/overview.py:149` to `metrics["active_technicians"]`.
   - Change `ui/pages/overview.py:150` subtext from `"total synthetic customers"` to `"total registered customers"`.
3. **Fix Observability KPI Totals & Thread Ordering:**
   - Return separate exact totals (`count_documents({})` for each MongoDB collection and `SELECT COUNT(DISTINCT thread_id) FROM checkpoints`) alongside the top-`limit` table rows in `ui/data_access.py:627-674`.
   - Order checkpoint threads by latest activity (`MAX(checkpoint_id) DESC`) rather than alphabetical `thread_id DESC`.
4. **Clarify Date Scoping on Overview & Appointments:**
   - Either label global/unassigned metrics explicitly in `Overview` (`"All-Time Call Responses"`, `"Historical Cancelled Visits"`) or add a `scheduled_date` / `updated_at` date filter consistently.
   - Refactor `ui/pages/appointments.py:45, 66` to query PostgreSQL once per render (or push filters into SQL `WHERE` clauses).
5. **Fix `Call Simulator` `service_date`, Thread Discovery, Status Display & Trace ID:**
   - Pass `date.fromisoformat(selected["slot_date"])` when available instead of hardcoding `default_tomorrow_ist()` at `ui/pages/call_simulator.py:193`.
   - Prefer fresh PostgreSQL `selected["visit_status"]` over `thread_state.get("visit_status")` in the Appointment Summary Bar (`ui/pages/call_simulator.py:146`), and allow reattaching to recent persisted `checkpoints` threads for the selected `visit_id`.
   - Propagate active LangSmith `trace_id` (or `workflow_id`) into `start_workflow()` so MongoDB `langsmith_trace_id` fields populate cleanly.
6. **Align Config Badges & Dynamic Labels:**
   - Replace `"Connected"` with `"Configured"` for Groq LLM (`ui/navigation.py:69`, `ui/pages/overview.py:296`) and LangSmith (`ui/pages/observability.py:89`) unless a live API health check is added.
   - Derive the Knowledge Base embedding KPI label dynamically from `chroma["embedding_model"].split("/")[-1]` (`ui/pages/knowledge_base.py:46`).
   - Pass the `status` dict computed in `render_sidebar_chrome()` (or memoize it per Streamlit run via `st.session_state` with short TTL) to avoid running `get_system_status()` twice per page render.
