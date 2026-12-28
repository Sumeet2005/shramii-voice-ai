# Shramii Voice AI — Automated & Manual Test Results Report

**Last Verified:** 2026-12-28 (Asia/Kolkata)\
**Repository:** `C:\Users\sumeet\Desktop\shramii-voice-ai`

---

## 1. Automated Validation Summary

| Check | Command | Passed | Failed | Skipped | Scope |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Full Offline Test Suite** | `.\.venv\Scripts\python.exe -m pytest -v` | **196** | **0** | **0** | All 17 test modules (calling, detail, decision, RAG, RAG performance cache, scheduler, seed, database, workflow, dashboard, audit fixes, duplicate prompts, RAG escalation dedup, DNC, No Answer & Human Review fixes, dynamic intelligence, and fallback-intent regressions) |
| **Fallback-Intent Regression Suite** | `.\.venv\Scripts\python.exe -m pytest tests/test_fallback_intent_regressions.py -v` | **46** | **0** | **0** | False-DNC prevention, negated-cancellation protection (pending & confirmed), dynamic `Asia/Kolkata` date injection, weekday/explicit/unrecognized date handling, expanded safety fallback + local denial handling, and Groq-outage safety |
| **Dynamic-Intelligence Suite** | `.\.venv\Scripts\python.exe -m pytest tests/test_dynamic_intelligence.py -v` | **15** | **0** | **0** | Negation/polarity, mocked Groq structured output, HITL safety bypass, dynamic date/slot matching, and centralized config policy |
| **Static Lint** | `.\.venv\Scripts\ruff.exe check .` | **0 errors** | **0** | **0** | Full codebase lint & line-length check (`All checks passed!`) |
| **Live Groq Check (Optional Standalone CLI)** | `.\.venv\Scripts\python.exe -m evaluation.verify_groq_live` | *Prior CLI run* | — | — | Not executed during offline `pytest` runs; requires live `GROQ_API_KEY` |
| **Live LangSmith Check (Optional Standalone CLI)** | `.\.venv\Scripts\python.exe -m evaluation.verify_langsmith_live` | *Prior CLI run* | — | — | Not executed during offline `pytest` runs; requires live `LANGSMITH_API_KEY` |

> **Automated Offline vs. Live Verification Distinction:**
> - **Automated Offline (`pytest` / `AppTest`):** All **196 passed, 0 failed, 0 skipped** tests run deterministically offline without live Groq or LangSmith API credentials, using rolled-back PostgreSQL savepoint transactions, isolated ChromaDB directories, and tracked MongoDB cleanup.
> - **Live API & Browser Checks:** Standalone live Groq (`evaluation.verify_groq_live`), live LangSmith (`evaluation.verify_langsmith_live`), and live browser visual checks were performed in prior standalone verification sessions and were **not** re-run during the latest offline bug-fix pass.

---

## 2. Eight Mandatory Assignment Scenarios

### Scenario 1 — Invalid Keypad Input (Press `7`)
- **Initial Conditions:** Customer has an active `pending_confirmation` visit assigned to a technician slot; outbound call started (`awaiting_menu_choice`).
- **User Input:** Keypad press `"7"`.
- **Agents Involved:** `dispatcher` → `calling_agent` → `end_node` (escalates via `decision_agent` → `human_handoff` only if `invalid_attempts >= 3`).
- **Expected Behaviour:** Record `INVALID_KEY`, keep visit status and slot unchanged, repeat localized 1/2/3 menu options.
- **Actual Observed Behaviour:** `CallingAgent` returns `CallResponseType.INVALID_KEY` (`target_visit_status=None`), repeats the three menu choices in the customer's language, increments `invalid_attempts`, and keeps `interaction_status = awaiting_customer`.
- **Database Impact:** PostgreSQL `call_responses` inserts `response_type='invalid_key'`, `pressed_key='7'`; `visits.status` and `technician_slots` unchanged; MongoDB `call_transcripts` appends the turn; PostgreSQL `checkpoints` updated.
- **Result:** **PASS** — Automated (`tests/test_workflow.py::test_assignment_scenario_1_invalid_key_7`, `tests/test_calling_agent.py::test_invalid_key_7_and_multiple_invalid_attempts_all_saved`) & Manual UI verified (Visit #14, Deepak Mishra).

---

### Scenario 2 — Customer Does Not Answer
- **Initial Conditions:** Active visit (`pending_confirmation` or previously `confirmed`) with an assigned slot; outbound call started.
- **User Input:** `No Answer` event (`simulate_no_answer`).
- **Agents Involved:** `dispatcher` → `calling_agent` → `decision_agent` → `end_node`.
- **Expected Behaviour:** Record `NO_ANSWER`, preserve existing PostgreSQL visit status and slot without allocating waiting-list customers, emit an accurate status-aware `decision_reason`, and log `hold_pending_no_answer` (`requires_human=False`).
- **Actual Observed Behaviour:**
  - For `pending_confirmation`: `"Customer did not respond; appointment remains pending confirmation."` (`preserved_visit_status="pending_confirmation"`).
  - For `confirmed`: `"Customer did not respond; previously confirmed appointment status is preserved pending follow-up."` (`preserved_visit_status="confirmed"`).
- **Database Impact:** PostgreSQL `call_responses` inserts `response_type='no_answer'`; `visits.status`, `visits.slot_id`, `technician_slots.is_available`, and `waiting_list` remain untouched; MongoDB `call_transcripts` records attempted call; MongoDB `agent_decision_logs` records `hold_pending_no_answer` with status-scoped `dedup_key` and `preserved_visit_status`.
- **Result:** **PASS** — Automated (`tests/test_workflow.py::test_assignment_scenario_2_no_answer`, `tests/test_no_answer_and_human_review_fixes.py::test_issue1_live_postgres_saver_no_answer_path_on_confirmed_visit`) & Manual UI verified.

---

### Scenario 3 — Customer Presses `1` and Then Changes Their Mind
- **Initial Conditions:** Customer presses `1` to confirm (`visits.status = 'confirmed'`, workflow in `detail_collection`).
- **User Input:** `"Actually, I will not be home."`
- **Agents Involved:** `dispatcher` (detects call-level interruption) → `calling_agent` → `decision_agent` → `end_node`.
- **Expected Behaviour:** Preserve prior `CONFIRMATION` audit row, log follow-up `RESCHEDULING` row, transition visit to `reschedule_requested`, keep current slot reserved until replacement is chosen, and present compatible available slots.
- **Actual Observed Behaviour:** Prior confirmation audit record is preserved, `DecisionAgent` emits `RECONSIDER_CONFIRMED_VISIT`, returns compatible `alternative_slots`, and updates visit to `reschedule_requested` while holding the original slot until replacement acceptance (at which point `reschedule_visit()` atomically swaps slots).
- **Database Impact:** PostgreSQL `call_responses` retains both `confirmation` and `rescheduling` rows chronologically; `visits.status` updates to `reschedule_requested` (then `rescheduled` upon slot acceptance, freeing the old slot atomically); MongoDB `agent_decision_logs` logs `reconsider_confirmed_visit` and `reschedule_appointment`.
- **Result:** **PASS** — Automated (`tests/test_workflow.py::test_assignment_scenario_3_change_of_mind_after_confirmation`, `tests/test_duplicate_messages.py::test_change_of_mind_and_rescheduling_still_work_with_clean_chronological_history`) & Manual UI verified (Visits #7 & #12).

---

### Scenario 4 — Ambiguous Preferred Time
- **Initial Conditions:** Customer confirmed visit and entered `detail_collection`.
- **User Input:** `"Come sometime after lunch, maybe."`
- **Agents Involved:** `dispatcher` → `detail_agent` → (`decision_agent` on repeated ambiguity) → `end_node`.
- **Expected Behaviour:** Preserve verbatim time wording, flag `preferred_time_is_clear = False` and `requires_clarification = True`, ask a focused follow-up for a specific window, and escalate to human coordinator if unresolved after `>= 2` clarification attempts. Never assign a slot automatically.
- **Actual Observed Behaviour:** `DetailAgent` preserves `"sometime after lunch, maybe"`, requests an explicit time window (`DetailNextAction.ASK_FOR_CLARIFICATION`), accepts a subsequent clear reply (`"Between 2 PM and 4 PM."`), or escalates with `UNCLEAR_CUSTOMER_RESPONSE` after repeated ambiguity.
- **Database Impact:** PostgreSQL `visits.preferred_time_text` stores customer wording without altering `slot_id`; MongoDB `extracted_details` records `requires_clarification` and `clarification_attempts`.
- **Result:** **PASS** — Automated (`tests/test_workflow.py::test_assignment_scenario_4_unclear_time_after_lunch_maybe`, `tests/test_detail_agent.py`) & Manual UI verified (Visit #9, Meera Deshmukh).

---

### Scenario 5 — Customer Requests an Already-Full Slot
- **Initial Conditions:** All compatible technician slots for the service date are booked (`is_available = False`) or the requested target slot is already reserved by another visit.
- **User Input:** Reschedule request (`3` / slot acceptance on a full slot).
- **Agents Involved:** `dispatcher` → `calling_agent` → `decision_agent` → `human_handoff` (LangGraph `interrupt()`).
- **Expected Behaviour:** Reject double-booking atomically without altering existing slot ownership, preserve customer's original slot, log `NO_AVAILABLE_SLOT` or `SCHEDULING_CONFLICT` escalation in MongoDB, and pause for human review.
- **Actual Observed Behaviour:** `services/scheduler.py` rejects the booked slot under `SELECT ... FOR UPDATE` and `uq_visits_slot_id`; `DecisionAgent` emits `ESCALATE_TO_HUMAN` (`NO_AVAILABLE_SLOT` / `SCHEDULING_CONFLICT`); LangGraph pauses cleanly at `human_handoff`.
- **Database Impact:** Original slot and competing booking remain untouched in PostgreSQL; MongoDB `agent_decision_logs` records one idempotent pending escalation linked to `thread_id`; PostgreSQL `checkpoints` holds the paused thread.
- **Result:** **PASS** — Automated (`tests/test_workflow.py::test_assignment_scenario_5_requested_slot_already_full`, `tests/test_scheduler.py::test_concurrent_slot_reservation_allows_only_one_winner`).

---

### Scenario 6 — Burning Smell / Smoke Safety Escalation
- **Initial Conditions:** Customer confirmed visit and is describing the appliance issue (or asking a question during the call).
- **User Input:** `"There is a burning smell and smoke coming from my washing machine motor!"`
- **Agents Involved:** `dispatcher` → `detail_agent` (or `rag_agent`) → `decision_agent` → `human_handoff` (`interrupt()`).
- **Expected Behaviour:** Detect `burning_smell`/`smoke` deterministically, classify `UrgencyLevel.CRITICAL`, provide calm safety instruction without DIY electrical repair advice, mark visit `escalated` in PostgreSQL (preserving slot), log single `URGENT_SAFETY` escalation in MongoDB, and pause thread for human operator resume.
- **Actual Observed Behaviour:** Short-circuits LLM repair advice, sets `safety_flags`, sets PostgreSQL `visits.status = 'escalated'`, persists single thread-linked `URGENT_SAFETY` record in MongoDB, and pauses at `human_handoff` until resumed via **Human Review** (`Command(resume=...)`).
- **Database Impact:** PostgreSQL `visits.status = 'escalated'` (restored cleanly on operator resolution); MongoDB `agent_decision_logs` has 1 `CRITICAL` `URGENT_SAFETY` escalation; PostgreSQL `checkpoints` persists pause and resume states.
- **Result:** **PASS** — Automated (`tests/test_workflow.py::test_assignment_scenario_6_burning_smell_urgent_handoff`, `tests/test_rag_escalation_dedup.py::test_urgent_safety_escalation_via_detail_and_rag_creates_single_record`, `tests/test_audit_fixes.py::test_fix2_isolated_unresolved_and_resolved_escalations_consistency`).

---

### Scenario 7 — Unsupported Refrigerator Compressor Replacement Pricing
- **Initial Conditions:** ChromaDB indexed with `faq.md` and demo `price_list.md` (`29` chunks, threshold `0.42`).
- **User Input:** `"How much does a refrigerator compressor replacement cost?"`
- **Agents Involved:** `dispatcher` → `calling_agent` → `rag_agent` → `decision_agent` → `human_handoff` (`interrupt()`).
- **Expected Behaviour:** Retrieve below threshold (`~0.37 < 0.42`), refuse to invent a price, return explicit human-specialist referral, create exactly one authoritative thread-linked `UNSUPPORTED_RAG_QUESTION` escalation in MongoDB, and pause for Human Review.
- **Actual Observed Behaviour:** `KnowledgeRetriever` rejects below-threshold chunks; `RAGService` returns `is_supported=False, requires_human=True` with zero invented currency figures; `rag_agent_node` passes `log_handoff=False` so `human_handoff_node` creates exactly one deduplicated, thread-linked MongoDB escalation.
- **Database Impact:** PostgreSQL `visits.status` preserved; PostgreSQL `checkpoints` paused at `human_handoff`; MongoDB `agent_decision_logs` contains 1 pending `UNSUPPORTED_RAG_QUESTION` document linked to `thread_id`.
- **Result:** **PASS** — Automated (`tests/test_workflow.py::test_assignment_scenario_7_unknown_repair_cost_rag_handoff`, `tests/test_rag_escalation_dedup.py`, `tests/test_rag.py`) & Manual UI verified.

---

### Scenario 8 — Customer Requests Do Not Call
- **Initial Conditions:** Customer has an active call (`customers.do_not_call = False`).
- **User Input:** `"Please do not call me again."`
- **Agents Involved:** `dispatcher` → `calling_agent` → `decision_agent` → `end_node`.
- **Expected Behaviour:** Persist `customers.do_not_call = True` in PostgreSQL, record `DO_NOT_CALL` call response, emit `RESPECT_DO_NOT_CALL` with `requires_human = False` and `review_status = "not_required"`, complete cleanly without pausing LangGraph or cluttering Human Review, and block all subsequent outbound calls.
- **Actual Observed Behaviour:** PostgreSQL `customers.do_not_call` flips to `True`; MongoDB `agent_decision_logs` records `decision='respect_do_not_call'`, `requires_human=False`, `human_review_status='not_required'`; workflow completes cleanly; any new `start_workflow()` returns `InteractionStatus.BLOCKED`.
- **Database Impact:** PostgreSQL `customers.do_not_call = True`, `call_responses` logs `do_not_call`; MongoDB `agent_decision_logs` logs non-human-review `respect_do_not_call`; future calls blocked at `CallService.start_call()`.
- **Result:** **PASS** — Automated (`tests/test_workflow.py::test_assignment_scenario_8_do_not_call_persists_and_blocks_future_workflow`, `tests/test_dnc_workflow.py`) & Manual UI verified (Visit #14).

---

## 3. Additional Verification & Regression Coverage

| Verification Area | Automated Evidence | Manual / Live Evidence |
| :--- | :--- | :--- |
| **Fallback-Intent Critical Bug Fixes (False DNC, Negated Cancellation, Dynamic Dates, Expanded Safety)** | `tests/test_fallback_intent_regressions.py` (`46/46` passing, `0` skipped) + `tests/test_dynamic_intelligence.py` (`15/15` passing, `0` skipped) | Verified completely offline (no live Groq credentials required); confirms zero false DNC persistence, zero accidental cancellation/slot release across pending & confirmed states, dynamic `Asia/Kolkata` date/weekday injection + `UnrecognizedDateError` guard, and burning/melting safety escalation with local denial handling |
| **No Answer Status-Preservation Regression Fix** | `tests/test_no_answer_and_human_review_fixes.py` (4 Issue 1 tests, including real `PostgresSaver` live-stack test asserting `preserved_visit_status="confirmed"`, status-accurate `reason`, 6-segment `dedup_key`, unchanged slot/technician/waitlist) | Verified live after restarting Streamlit cleanly |
| **Human Review Context & Mandatory Note Validation** | `tests/test_no_answer_and_human_review_fixes.py` (4 Issue 2 tests: Window AC vs. Refrigerator context preservation, blank/whitespace note rejection at Pydantic + Service + UI AppTest layers, exact verbatim note storage, historical record non-mutation) | Verified live in **Human Review** UI (Pending + Resolved tabs) |
| **Duplicate Confirmation Prompt Elimination (EN/HI/Hinglish)** | `tests/test_duplicate_messages.py` (`7/7` passing including Call Simulator `AppTest` across reruns) | Verified live in browser on fresh conversations |
| **English & Hindi Supported RAG Retrieval** | `tests/test_rag.py` (`9/9` passing) | Live ChromaDB + Groq tested in **Knowledge Base** RAG Tester (`"How much does washing machine drainage repair cost?"` → score `0.5606 >= 0.42`, grounded demo INR range `₹499–₹899`, 2 cited `price_list.md` chunks) and `python -m evaluation.verify_groq_live` |
| **PostgreSQL Constraints & Concurrency Safety** | `tests/test_database.py` (`11/11`), `tests/test_seed.py` (`7/7`), `tests/test_scheduler.py` (`10/10` including multi-session race test) | Verified live in `pg_constraint` (`uq_visits_slot_id` + `excl_technician_slots_no_overlap`) |
| **LangGraph Checkpoints & Resume Across Runners** | `tests/test_workflow.py::test_postgres_checkpointer_human_interrupt_and_resume_across_runners` | Verified live in **Agent Workflow** and **Observability → LangGraph Checkpoints** |
| **LangSmith Successful & Controlled-Failure Traces** | `configure_langsmith_tracing()` offline guard tested in `tests/test_dashboard.py` | `python -m evaluation.verify_langsmith_live` verified HTTP `202` ingestion for both `shramii_voice_ai_verification_success` and `shramii_voice_ai_verification_controlled_failure` with 0 privacy leaks |
| **Enterprise UI Visual Verification (All 8 Pages)** | `tests/test_audit_fixes.py::test_all_8_dashboard_pages_render_cleanly` (`8/8`), `tests/test_dashboard.py` (`9/9`) | Inspected live in browser across all 8 pages at both `1536×864` and `1366×768` (expanded + collapsed sidebar, IVR keypad fit, dark-mode Mermaid SVG, Aurora Glass contrast) |

### LangSmith Trace Evidence

Both screenshots below were captured directly from the LangSmith web UI for the `shramii-voice-ai` project and contain no credentials or customer phone numbers.

#### 1. Successful LangGraph Execution Trace

Captures a live multi-turn `LangGraph` workflow execution from the Streamlit Call Simulator (`channel: streamlit_simulator`, `event_type: no_answer`, `current_stage: decision_completed`), showing the full span hierarchy across `dispatcher`, `calling_agent`, `decision_agent`, and `end_node` together with each conditional routing step.

![Successful LangGraph execution trace in LangSmith](evidence/langsmith_successful_trace.png)

#### 2. Controlled Failure Trace (`IntentionalLangSmithVerificationError`)

Captures the `shramii_voice_ai_verification_controlled_failure` trace generated by `python -m evaluation.verify_langsmith_live` (`scenario: deliberate_exception_observability_check`, `intentional_test: true`, `synthetic: true`). This is an **intentional controlled failure** (`IntentionalLangSmithVerificationError`) triggered solely to verify error-trace capture and observability in LangSmith—not an accidental application failure or production defect.

![Controlled synthetic failure trace showing IntentionalLangSmithVerificationError in LangSmith](evidence/langsmith_failed_trace.png)
