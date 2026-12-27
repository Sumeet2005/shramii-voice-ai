# Shramii Voice AI — Voice Simulation vs. Production Telephony Architecture

This document explicitly distinguishes what Shramii Voice AI **implements today** from what is **not implemented** and how a real telephony provider (Twilio or Exotel) would integrate in production.

---

## 1. What Is Implemented Today

Shramii Voice AI currently implements a **deterministic text, IVR-keypad, and pasted-transcript call simulator** inside the Streamlit Operations Console (`ui/pages/call_simulator.py`) connected to the real LangGraph workflow (`graph/runner.py`) and backend services (`services/call_service.py`, `services/detail_service.py`, `services/decision_service.py`):

- **Simulated IVR Keypad (`Call Simulator`):**
  - Five interactive keypad buttons: `1 · Confirm`, `2 · Cancel`, `3 · Reschedule`, `7 · Invalid Key`, and `No Answer`.
  - Each press invokes `WorkflowRunner.submit_menu_response(thread_id, key)` or `WorkflowRunner.simulate_no_answer(thread_id)`, executing real PostgreSQL `call_responses` logging, deterministic `CallingAgent` transitions, PostgreSQL slot/visit updates, and MongoDB `call_transcripts` persistence.
- **Typed Customer Messages & Pasted Speech Transcripts:**
  - The Call Simulator form accepts customer text in two explicitly labeled text-simulation modes mapped to `DetailInputSource`:
    - **`Typed Text`** (`DetailInputSource.TYPED_TEXT`)
    - **`Speech Transcript (Text Input)`** (`DetailInputSource.SPEECH_TRANSCRIPT`) — explicitly labeled as pasted text input representing an ASR transcript, **not** live microphone capture.
- **Multilingual English, Hindi & Hinglish Support:**
  - `CallingAgent` provides localized deterministic greetings, keypad acknowledgments, invalid-key prompts, no-answer notices, and Do-Not-Call confirmations in `en`, `hi` (Devanagari), and `hinglish` (`agents/calling_agent.py`, `database/enums.py::normalize_language`).
  - `DetailAgent` extracts structured fields (`appliance_problem`, `service_address`, `address_landmark`, `preferred_time_text`, `urgency_level`, `safety_flags`) across English, Hindi, and Hinglish turns via Groq (`openai/gpt-oss-120b`, strict JSON Schema) and replies in the customer's language.
  - `RAGService` embeds English, Hindi, and Hinglish queries locally via `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` against ChromaDB and generates grounded answers in the customer's preferred language.

---

## 2. What Is NOT Implemented Today

To avoid any misrepresentation, the following real-time voice/telephony components are **not implemented** in the current repository:

- **No PSTN / SIP / Telecom Dialing:** The app does not place real outbound phone calls over mobile or landline networks.
- **No Twilio or Exotel SDK / Webhook Receiver:** No Twilio, Exotel, Plivo, or FastAPI HTTP webhook server exists in this codebase.
- **No Live Microphone Audio Capture:** There is no browser WebRTC/microphone recorder in Streamlit.
- **No Live ASR (Speech-to-Text):** Audio streams are not transcribed in real time; speech-mode testing uses pasted text transcripts (`DetailInputSource.SPEECH_TRANSCRIPT`).
- **No TTS (Text-to-Speech) Audio Synthesis:** Agent replies are rendered as text chat bubbles in Streamlit and stored in MongoDB `call_transcripts`, not synthesized into voice audio.

---

## 3. Proposed Production Telephony Adapter Architecture (Future Extension)

Because `CallingAgent`, `CallService`, `DetailService`, `DecisionService`, and `WorkflowRunner` are **completely decoupled from Streamlit** and accept plain strings/enums, a production telephony gateway can wrap the existing LangGraph `WorkflowRunner` without rewriting agent or scheduling logic:

```mermaid
flowchart LR
    CUST["Customer Phone (PSTN)"] <--> PROV["Twilio / Exotel Voice Gateway (Proposed)"]
    PROV <-->|Signed Webhooks / Media Stream| API["FastAPI Telephony Adapter (Proposed)"]
    API <-->|Audio <-> Text| VOICE["Streaming ASR (Deepgram/Whisper) + TTS (ElevenLabs/Azure) (Proposed)"]
    API -->|start_workflow / submit_menu_response / submit_customer_message / simulate_no_answer| WR["Existing WorkflowRunner (Implemented)"]
    WR --> DB["Existing PostgreSQL + MongoDB + ChromaDB (Implemented)"]
```

### How Existing Methods Map to Telephony Events (Proposed)
1. **Outbound Call Initiation:** A scheduled dispatch worker queries `visits` in `pending_confirmation` (`do_not_call = false`), calls `WorkflowRunner.start_workflow(customer_id, visit_id, thread_id=f"call-{call_sid}")`, synthesizes the localized greeting via TTS, and initiates the call via Twilio/Exotel REST API.
2. **DTMF Keypad Input:** When the customer presses `1`, `2`, `3`, or `7` on their phone keypad, the webhook receives `Digits` and calls `WorkflowRunner.submit_menu_response(thread_id, digits)`.
3. **Spoken Utterance (ASR):** Streaming ASR transcribes English/Hindi/Hinglish speech and forwards finalized utterances to `WorkflowRunner.submit_customer_message(thread_id, transcript, input_source=DetailInputSource.SPEECH_TRANSCRIPT)`.
4. **No Answer / Busy / Ring Timeout:** Provider call-status callback (`CallStatus = no-answer | busy`) invokes `WorkflowRunner.simulate_no_answer(thread_id)`, preserving existing PostgreSQL appointment status and scheduling a bounded retry.
5. **Human Handoff (`interrupt`):** When `WorkflowRunResult.interaction_status == AWAITING_HUMAN_REVIEW` (e.g., `burning_smell` critical safety hazard), the telephony adapter immediately plays a calm safety transfer prompt and warm-transfers the live call (or opens a priority callback ticket in **Human Review**).

---

## 4. Security, Consent & Webhook Validation Considerations (Proposed for Production)

- **Webhook Signature Verification:** Verify `X-Twilio-Signature` or Exotel HMAC headers against the exact URL and form/JSON payload before passing any event into `WorkflowRunner`.
- **Consent & DND/TRAI Compliance:** Check both Indian TRAI DND status and PostgreSQL `customers.do_not_call` before dialing; honor instant opt-out mid-call (`RESPECT_DO_NOT_CALL`); restrict automated dialing to permitted IST calling hours (e.g., 09:00–20:00 IST).
- **Idempotent Webhook Delivery:** Deduplicate retried provider callbacks using `(CallSid, EventSequence)` so duplicate webhooks never double-record `call_responses` or double-advance LangGraph turns.
- **PII & Recording Governance:** Mask phone numbers in logs and observability traces (already enforced in UI and LangSmith), encrypt call recordings/transcripts at rest, and apply retention policies.
- **Latency & Fallback Guardrails:** Enforce strict per-turn LLM timeouts with immediate deterministic voice fallback ("Let me connect you to a specialist") if Groq or ASR latency exceeds telephony tolerances.
