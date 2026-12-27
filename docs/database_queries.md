# Shramii Voice AI — Verified Database Queries Reference

This reference documents **non-destructive, read-only** PostgreSQL SQL and MongoDB queries verified directly against the actual schemas in `database/models.py`, `database/migrations.py`, `database/mongodb.py`, and `graph/checkpointer.py`.

> **Safety Note:** Every query below is strictly read-only (`SELECT` / `find` / `aggregate`). No `INSERT`, `UPDATE`, `DELETE`, `DROP`, or `TRUNCATE` statements are included.

---

## Part 1 — PostgreSQL Queries (`shramii_voice_ai`)

All PostgreSQL dates and times are stored and evaluated in the `Asia/Kolkata` timezone.

### 1.1 All Appointments for a Service Date

- **What it retrieves:** Every booked repair visit for a given service date joined with customer name, masked phone pattern, appliance, status, time window, and assigned technician.
- **Why it is useful:** Powers the **Appointments** console and daily dispatch verification.
- **Expected fields:** `visit_id`, `customer_name`, `preferred_language`, `do_not_call`, `appliance_type`, `problem_description`, `address_landmark`, `visit_status`, `slot_date`, `start_time`, `end_time`, `technician_name`.

```sql
SELECT
    v.id AS visit_id,
    c.full_name AS customer_name,
    c.preferred_language,
    c.do_not_call,
    v.appliance_type,
    v.problem_description,
    v.address_landmark,
    v.status AS visit_status,
    ts.slot_date,
    ts.start_time,
    ts.end_time,
    t.full_name AS technician_name
FROM visits AS v
INNER JOIN customers AS c
    ON c.id = v.customer_id
INNER JOIN technician_slots AS ts
    ON ts.id = v.slot_id
INNER JOIN technicians AS t
    ON t.id = ts.technician_id
WHERE ts.slot_date = DATE '2026-12-28'
ORDER BY ts.start_time ASC, v.id ASC;
```

*(For dynamic "tomorrow in Asia/Kolkata", replace `DATE '2026-12-28'` with `(CURRENT_TIMESTAMP AT TIME ZONE 'Asia/Kolkata')::date + INTERVAL '1 day'`.)*

---

### 1.2 Tomorrow's (or Selected Date's) Schedule Grouped by Technician (Booked & Open Slots)

- **What it retrieves:** Complete technician-grouped dispatch board showing every active technician's slots in chronological order, distinguishing `BOOKED` slots (with customer/appliance/visit status) from `AVAILABLE` open slots.
- **Why it is useful:** Directly answers the assignment requirement for tomorrow's schedule grouped by technician and mirrors `services/scheduler.py::build_technician_schedule()`.
- **Expected fields:** `technician_id`, `technician_name`, `specialization`, `is_active`, `slot_id`, `slot_date`, `start_time`, `end_time`, `slot_state`, `visit_id`, `visit_status`, `customer_name`, `appliance_type`, `address_landmark`.

```sql
SELECT
    t.id AS technician_id,
    t.full_name AS technician_name,
    t.specialization,
    t.is_active,
    ts.id AS slot_id,
    ts.slot_date,
    ts.start_time,
    ts.end_time,
    CASE
        WHEN v.id IS NOT NULL THEN 'BOOKED'
        WHEN ts.is_available AND t.is_active THEN 'AVAILABLE'
        ELSE 'UNAVAILABLE'
    END AS slot_state,
    v.id AS visit_id,
    v.status AS visit_status,
    c.full_name AS customer_name,
    v.appliance_type,
    v.address_landmark
FROM technicians AS t
LEFT JOIN technician_slots AS ts
    ON ts.technician_id = t.id
   AND ts.slot_date = DATE '2026-12-28'
LEFT JOIN visits AS v
    ON v.slot_id = ts.id
LEFT JOIN customers AS c
    ON c.id = v.customer_id
ORDER BY t.id ASC, ts.start_time ASC;
```

**Grouped Summary Aggregation by Technician:**

```sql
SELECT
    t.id AS technician_id,
    t.full_name AS technician_name,
    t.specialization,
    COUNT(ts.id) AS total_slots,
    COUNT(v.id) AS booked_slots,
    COUNT(ts.id) FILTER (WHERE v.id IS NULL AND ts.is_available AND t.is_active) AS open_slots,
    COUNT(v.id) FILTER (WHERE v.status = 'confirmed') AS confirmed_visits,
    COUNT(v.id) FILTER (WHERE v.status = 'pending_confirmation') AS pending_visits
FROM technicians AS t
LEFT JOIN technician_slots AS ts
    ON ts.technician_id = t.id
   AND ts.slot_date = DATE '2026-12-28'
LEFT JOIN visits AS v
    ON v.slot_id = ts.id
GROUP BY t.id, t.full_name, t.specialization
ORDER BY t.id ASC;
```

---

### 1.3 Appointment Status Counts

- **What it retrieves:** Breakdown of visits by lifecycle status (`pending_confirmation`, `confirmed`, `rescheduled`, `reschedule_requested`, `cancelled`, `escalated`, etc.).
- **Why it is useful:** Feeds **Overview** KPIs and status distribution analytics.
- **Expected fields:** `status`, `visit_count`.

```sql
SELECT
    v.status,
    COUNT(*) AS visit_count
FROM visits AS v
LEFT JOIN technician_slots AS ts
    ON ts.id = v.slot_id
WHERE ts.slot_date = DATE '2026-12-28'
   OR v.slot_id IS NULL
GROUP BY v.status
ORDER BY visit_count DESC, v.status ASC;
```

---

### 1.4 Waiting-List Customers Ordered by Scheduling Priority

- **What it retrieves:** Active waiting-list queue ordered by the exact deterministic promotion hierarchy (`urgent > high > normal > low`, then FIFO `created_at`).
- **Why it is useful:** Demonstrates how `allocate_best_waiting_list_customer()` selects the next eligible replacement customer when a slot is cancelled.
- **Expected fields:** `waiting_list_id`, `customer_id`, `customer_name`, `requested_date`, `appliance_type`, `issue_description`, `preferred_time_text`, `priority`, `status`, `created_at`.

```sql
SELECT
    wl.id AS waiting_list_id,
    c.id AS customer_id,
    c.full_name AS customer_name,
    wl.requested_date,
    wl.appliance_type,
    wl.issue_description,
    wl.preferred_time_text,
    wl.priority,
    wl.status,
    wl.created_at
FROM waiting_list AS wl
INNER JOIN customers AS c
    ON c.id = wl.customer_id
WHERE wl.status = 'waiting'
ORDER BY
    CASE wl.priority
        WHEN 'urgent' THEN 1
        WHEN 'high' THEN 2
        WHEN 'normal' THEN 3
        ELSE 4
    END ASC,
    wl.created_at ASC,
    wl.id ASC;
```

---

### 1.5 Visits with Do Not Call (`do_not_call = TRUE`) Enabled

- **What it retrieves:** Every customer opted out of automated calls along with their associated visit and slot context.
- **Why it is useful:** Audits compliance with Do-Not-Call suppression enforced by `CallService.start_call()` (`CustomerDoNotCallError`).
- **Expected fields:** `customer_id`, `customer_name`, `do_not_call`, `visit_id`, `appliance_type`, `visit_status`, `slot_date`, `start_time`.

```sql
SELECT
    c.id AS customer_id,
    c.full_name AS customer_name,
    c.do_not_call,
    v.id AS visit_id,
    v.appliance_type,
    v.status AS visit_status,
    ts.slot_date,
    ts.start_time
FROM customers AS c
LEFT JOIN visits AS v
    ON v.customer_id = c.id
LEFT JOIN technician_slots AS ts
    ON ts.id = v.slot_id
WHERE c.do_not_call IS TRUE
ORDER BY c.id ASC, v.id ASC;
```

---

### 1.6 Non-Mutating Verification of Double-Booking & Overlapping Slot Constraints

- **What it retrieves:** Live PostgreSQL engine constraints proving both `uq_visits_slot_id` (`UNIQUE (slot_id)`) and `excl_technician_slots_no_overlap` (`EXCLUDE USING gist`) are active, plus a read-only overlap audit query that must return **0 rows**.
- **Why it is useful:** Proves double-booking prevention is enforced at the database engine level without mutating data.
- **Expected fields:** `table_name`, `constraint_name`, `constraint_type`, `definition` (and 0 overlapping pairs).

```sql
-- 1. Inspect active PostgreSQL constraints on visits and technician_slots
SELECT
    rel.relname AS table_name,
    con.conname AS constraint_name,
    con.contype AS constraint_type,
    pg_get_constraintdef(con.oid) AS definition
FROM pg_constraint AS con
INNER JOIN pg_class AS rel
    ON rel.oid = con.conrelid
WHERE rel.relname IN ('visits', 'technician_slots')
  AND con.conname IN (
      'uq_visits_slot_id',
      'excl_technician_slots_no_overlap',
      'uq_technician_slots_tech_date_start',
      'ck_technician_slots_end_after_start'
  )
ORDER BY rel.relname, con.conname;

-- 2. Verify zero overlapping technician slots exist (expected: 0 rows)
SELECT
    a.technician_id,
    a.slot_date,
    a.id AS slot_a_id,
    b.id AS slot_b_id,
    a.start_time AS a_start,
    a.end_time AS a_end,
    b.start_time AS b_start,
    b.end_time AS b_end
FROM technician_slots AS a
INNER JOIN technician_slots AS b
    ON a.technician_id = b.technician_id
   AND a.slot_date = b.slot_date
   AND a.id < b.id
   AND a.start_time < b.end_time
   AND b.start_time < a.end_time;
```

---

### 1.7 Latest Persisted LangGraph Checkpoint Threads (PostgreSQL `checkpoints`)

- **What it retrieves:** Distinct LangGraph workflow `thread_id`s ordered chronologically by latest checkpoint timestamp.
- **Why it is useful:** Mirrors the **Observability → LangGraph Checkpoints** and **Agent Workflow** thread inspector.
- **Expected fields:** `thread_id`, `checkpoint_count`, `last_updated_at`.

```sql
SELECT
    thread_id,
    COUNT(*) AS checkpoint_count,
    MAX(checkpoint->>'ts') AS last_updated_at
FROM checkpoints
GROUP BY thread_id
ORDER BY MAX(checkpoint->>'ts') DESC NULLS LAST, thread_id DESC
LIMIT 30;
```

---

## Part 2 — MongoDB Queries (`shramii_voice_ai`)

All queries target the three collections defined in `database/mongodb.py`: `call_transcripts`, `extracted_details`, and `agent_decision_logs`.

### 2.1 Example `agent_decision_logs` Document (Human Escalation + Resolution)

```json
{
  "customer_id": 12,
  "visit_id": 13,
  "agent_name": "decision_agent",
  "decision": "escalate_to_human",
  "reason": "No knowledge-base chunk met relevance threshold 0.42 (top score: 0.41).",
  "requires_human": true,
  "urgency_level": "medium",
  "decision_metadata": {
    "dedup_key": "12:13:escalate_to_human:UNSUPPORTED_RAG_QUESTION",
    "escalation_category": "UNSUPPORTED_RAG_QUESTION",
    "human_review_status": "resolved",
    "appliance_type": "Window Air Conditioner",
    "recommended_human_action": "Provide verified human answer to customer's unsupported pricing/policy question.",
    "original_customer_message": "What is the exact cost to replace my window AC compressor?",
    "thread_id": "sim-13-db8e92b9",
    "workflow_id": "wf-bcb0f6a33650",
    "human_resolution": {
      "status": "resolved",
      "reviewer_note": "Reviewed unsupported window AC compressor pricing request; advised customer that an on-site technician inspection is required.",
      "resolution_category": "manual_specialist_response",
      "resolved_by": "ops_supervisor",
      "updated_visit_status": "confirmed"
    }
  },
  "langsmith_trace_id": null,
  "timestamp": "2026-12-27T20:22:01.469+05:30"
}
```

---

### 2.2 Latest Call Transcripts

- **What it retrieves:** Most recent simulated call transcripts with customer/visit IDs, language, channel, and chronological `messages[]`.
- **Why it is useful:** Audits exact multilingual conversation history persisted by `CallService`.
- **Expected fields:** `_id`, `customer_id`, `visit_id`, `language`, `channel`, `messages`, `langsmith_trace_id`, `timestamp`.

```javascript
db.call_transcripts
  .find(
    {},
    {
      customer_id: 1,
      visit_id: 1,
      language: 1,
      channel: 1,
      messages: 1,
      langsmith_trace_id: 1,
      timestamp: 1
    }
  )
  .sort({ timestamp: -1 })
  .limit(20);
```

---

### 2.3 Extracted Details by Visit ID

- **What it retrieves:** The upserted `DetailAgent` extraction document for a specific `visit_id`, including normalized fields, confidence score, safety flags, and raw multi-turn history.
- **Why it is useful:** Verifies structured LLM extraction output synced alongside PostgreSQL `visits`.
- **Expected fields:** `_id`, `customer_id`, `visit_id`, `appliance_problem`, `address_landmark`, `preferred_time`, `extracted_json`, `extraction_metadata`, `timestamp`.

```javascript
db.extracted_details
  .find({ visit_id: 9 })
  .sort({ timestamp: -1 });
```

---

### 2.4 Human Escalation Cases with Pending Review

- **What it retrieves:** All unresolved human-review cases (`requires_human: true` whose `decision_metadata.human_review_status` is missing, `null`, or `"pending"`), sorted by recency.
- **Why it is useful:** Matches `database/mongodb.py::unresolved_human_escalation_filter()` used by **Overview**, **Technician Schedule**, and **Human Review → Pending Review**.
- **Expected fields:** `_id`, `customer_id`, `visit_id`, `agent_name`, `decision`, `reason`, `urgency_level`, `decision_metadata.escalation_category`, `decision_metadata.original_customer_message`, `decision_metadata.thread_id`, `timestamp`.

```javascript
db.agent_decision_logs
  .find({
    requires_human: true,
    $or: [
      { "decision_metadata.human_review_status": { $exists: false } },
      { "decision_metadata.human_review_status": null },
      { "decision_metadata.human_review_status": "pending" }
    ]
  })
  .sort({ timestamp: -1 });
```

---

### 2.5 Resolved Human-Review Cases

- **What it retrieves:** Historical escalations that operators have already resolved, approved, or rejected, preserving both the original escalation payload and `decision_metadata.human_resolution`.
- **Why it is useful:** Matches `database/mongodb.py::resolved_human_escalation_filter()` powering **Human Review → Resolved History**.
- **Expected fields:** `_id`, `customer_id`, `visit_id`, `reason`, `decision_metadata.escalation_category`, `decision_metadata.original_customer_message`, `decision_metadata.human_review_status`, `decision_metadata.human_resolution`, `decision_metadata.resolved_at`.

```javascript
db.agent_decision_logs
  .find({
    requires_human: true,
    "decision_metadata.human_review_status": {
      $in: ["resolved", "approved", "rejected"]
    }
  })
  .sort({ "decision_metadata.resolved_at": -1, timestamp: -1 });
```

---

### 2.6 Decision Logs by Visit ID

- **What it retrieves:** Complete chronological audit trail of every `DecisionAgent` decision recorded for a visit (confirmations, reschedules, status-aware no-answer holds, DNC opt-outs, escalations).
- **Why it is useful:** Traces full lifecycle decisions per appointment, including `decision_metadata.preserved_visit_status` and `decision_metadata.dedup_key`.
- **Expected fields:** `_id`, `agent_name`, `decision`, `reason`, `requires_human`, `urgency_level`, `decision_metadata`, `timestamp`.

```javascript
db.agent_decision_logs
  .find({ visit_id: 9 })
  .sort({ timestamp: -1 });
```

---

### 2.7 LangGraph Thread-Linked Audit History in MongoDB

- **What it retrieves:** All MongoDB decision/escalation logs carrying a persisted LangGraph `thread_id` and `workflow_id` (enabling cross-database correlation with PostgreSQL `checkpoints`).
- **Why it is useful:** Links resumable HITL threads in PostgreSQL `checkpoints` to their authoritative MongoDB audit documents.
- **Expected fields:** `_id`, `customer_id`, `visit_id`, `decision`, `decision_metadata.thread_id`, `decision_metadata.workflow_id`, `decision_metadata.human_review_status`, `timestamp`.

```javascript
db.agent_decision_logs
  .find(
    { "decision_metadata.thread_id": { $exists: true, $ne: null } },
    {
      customer_id: 1,
      visit_id: 1,
      decision: 1,
      reason: 1,
      "decision_metadata.thread_id": 1,
      "decision_metadata.workflow_id": 1,
      "decision_metadata.escalation_category": 1,
      "decision_metadata.human_review_status": 1,
      timestamp: 1
    }
  )
  .sort({ timestamp: -1 });
```
