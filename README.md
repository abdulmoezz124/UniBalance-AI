# UniBalance AI

**See the consequences before you make the decision.**

UniBalance AI is an intelligent student decision-making and digital wellbeing assistant designed for university students balancing tight budgets, approaching academic deadlines, fixed commitments, and protected rest.

---

## Problem & Solution

University students routinely face everyday trade-offs—whether to attend a social outing, buy study gear, or recover after an unexpected delay—without seeing the concrete downstream impact on upcoming deadlines or cash survival until their next allowance. Generic AI chatbots can suggest plans, but they frequently miscalculate budgets, ignore protected sleep, or overlook overlapping deadlines.

**UniBalance AI separates creative reasoning from hard math:**
- **Gemini** extracts structured facts from natural English and proposes three distinct, realistic alternatives.
- **Python** independently computes every budget, schedule, deadline slack, protected sleep/commitment check, and verification decision.
- **No AI claim is trusted blindly:** invalid proposals are rejected with exact expected-vs-proposed reasons, given at most one targeted AI revision round, and backed by a deterministic Python fallback.

---

## Key Differentiators

- **Independent Python Verification:** Recomputes all integer-PKR budgets, integer-minute `Asia/Karachi` schedules, overlaps, protected sleep/meals, and deadlines from authoritative inputs before marking any option **Verified**.
- **Visible Verification Audit Log:** Surfaces every recorded stage—extraction, baseline math, AI proposals, rejections, AI revision, deterministic fallback, local assumption edits, and recovery replans—without fabricating events.
- **Zero-API Assumption Editing ("What UniBalance understood"):** Users can correct any interpreted balance, daily expense, activity cost/duration, or task deadline (including AI-estimated or missing deadlines) and recalculate all options, charts, and recommendations locally with **0 Gemini calls**.
- **Adaptive Disruption Recovery ("Plans changed?"):** Simulates unexpected lost time and extra expenses from the baseline plan without double-counting disruptions or inventing completed work, with one-click restoration.
- **Offline Voice Input:** Native browser microphone recording transcribed on the application server with offline `faster-whisper` (`base`, CPU `int8`), populating an editable text box before any AI call is triggered.

---

## Core Features

- **Voice & Text Input (`Record → Stop → Transcribe → Edit → Analyze`):** Works with voice or direct typing; Gemini is only called when the user explicitly clicks **Analyze Decision** (or **Run AI Analysis** on a demo).
- **Recommended Decision & Executive KPIs:** Highlights the top verified balanced choice (rather than blindly defaulting to postponement when safe margins exist), conditional verification status, projected surplus/shortfall, available free time, minimum deadline slack, and financial runway.
- **Side-by-Side Option Comparison:** Compares up to three alternatives with opportunity costs, provenance badges (*AI Proposal*, *AI Revision*, *Python Fallback*, *Demo Preset*), and explicit rejection reasons.
- **Interactive Plotly Visuals:**
  - **My Schedule:** `Asia/Karachi` (PKT) timeline handling overnight sleep/work blocks cleanly, plus chronological agenda and per-task deadline slack.
  - **Financial Outlook:** Option balance comparison bar chart (highlighting shortfalls) and day-by-day projected cash runway.
- **Personalized Student Profiles & Portable JSON Save/Load:** Students can create and edit their own personal profile (budget, daily essentials, allowance countdown, reserved dues, bedtime/wake-up sleep window, academic tasks, and fixed commitments) without registration or a database, download it as `unibalance_profile.json`, and re-upload it in a future session—with zero Gemini calls and complete isolation from synthetic demo profiles.
- **One-Click Synthetic Demos:** Instant Python-only scenarios requiring no API key.

---

## Architecture

```mermaid
flowchart TD
    U["Student Input (Voice or Text)"] --> V["Offline Whisper Service (faster-whisper base CPU)"]
    V --> E["Editable Decision Text (Streamlit Session State)"]
    U --> E
    E -->|"Explicit Analyze Click"| A["Stage A: Gemini Structured Extraction"]
    A -->|"Explicit User > Profile > AI Estimate"| B["Stage B: Python Baseline Constraints (PKR & PKT Minutes)"]
    B --> C["Stage C: Gemini Proposes 3 Distinct Options"]
    C --> D["Stage D: Independent Python Engine & Verifier"]
    D -->|"Repairable Rejection"| R["Stage E: Max 1 Combined AI Revision Call"]
    R --> D2["Independent Python Reverification"]
    D -->|"All Valid"| K["Balanced Deterministic Ranking & Dashboard"]
    D2 -->|"Verified"| K
    D2 -->|"Still Invalid"| F["Stage F: Deterministic Python Fallback"]
    F --> K
    K -->|"Edit Assumptions / Plans Changed? (0 AI Calls)"| L["Local Python Recalculation & Recovery"]
    L --> K
```

---

## Technology Stack

| Layer | Technology |
| :--- | :--- |
| **Language & Runtime** | Python 3.12 |
| **Web UI & Visuals** | Streamlit (`st.audio_input`, `st.session_state`), Plotly, Pandas |
| **Data Validation** | Pydantic v2 (`Asia/Karachi` timezone-aware datetimes, integer minutes, integer PKR) |
| **AI SDK & Models** | Official `google-genai` SDK (`gemini-3.5-flash-lite` primary, `gemini-3.6-flash` fallback) |
| **Offline Speech-to-Text** | `faster-whisper` (`base`, CPU `int8`), in-memory PyAV (`av`) & NumPy PCM decoding |
| **Testing** | `pytest`, Streamlit `AppTest` |

---

## Project Structure

```text
UniBalance-AI/
├── app.py                   # Streamlit entry point
├── core/
│   ├── schemas.py           # Pydantic v2 domain models & validators
│   ├── profiles.py          # Personal student profile models, baseline math & portable JSON I/O
│   ├── engine.py            # Deterministic EDF scheduler, finance & recovery engine
│   ├── verifier.py          # Independent plan verifier & deterministic fallback
│   └── agent.py             # Stages A-F orchestration, ranking & zero-API recalculation
├── services/
│   ├── gemini_service.py    # Lazy google-genai client, bounded fallback & telemetry
│   └── voice_service.py     # Lazy offline faster-whisper service (in-memory decode)
├── ui/
│   ├── dashboard.py         # KPIs, option cards, Plotly charts, assumptions, audit, recovery
│   ├── profile_manager.py   # Custom profile create/edit/load/download UI & session helpers
│   ├── voice_input.py       # Voice/text controls, profile selector & session-state helpers
│   └── styles.py            # Light SaaS theme CSS, HTML escaping & formatters
├── data/
│   ├── profiles.json        # Three anonymized synthetic Pakistani student profiles
│   └── scenarios.json       # Three relative-date demo scenarios
├── tests/                   # Automated unit, verification, agent, voice & AppTest suites
├── .streamlit/config.toml   # Light theme & headless server configuration
├── requirements.txt         # Cross-platform runtime dependencies
└── requirements-dev.txt     # Development & testing dependencies (pytest)
```

---

## Local Installation & Execution

### Prerequisites
- Python **3.12** (3.11+ compatible)
- Git

### Windows (PowerShell)

```powershell
git clone <repository-url>
cd UniBalance-AI

# Create and activate virtual environment
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install runtime and test dependencies
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt

# Configure local environment variables (optional for Python-only demos)
Copy-Item .env.example .env
# Edit .env and add your GEMINI_API_KEY

# Launch Streamlit
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### Linux / macOS

```bash
git clone <repository-url>
cd UniBalance-AI

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt

cp .env.example .env
# Edit .env and add your GEMINI_API_KEY

python -m streamlit run app.py
```

---

## Environment Variables

Copy `.env.example` to `.env` for local development (never commit `.env`):

```env
# Required for live Gemini extraction and AI option proposals
GEMINI_API_KEY=

# Optional comma-separated model priority override
# GEMINI_MODELS=gemini-3.5-flash-lite,gemini-3.6-flash
```

Without `GEMINI_API_KEY`, all three one-click demo scenarios, local assumption editing, financial/schedule charts, verification audit, and disruption recovery remain fully functional in Python-only mode.

---

## Streamlit Community Cloud Deployment

1. Push the repository to GitHub (confirm `.env`, `.streamlit/secrets.toml`, `.venv/`, and model weights are not tracked).
2. In **Streamlit Community Cloud**, create a new app pointing to:
   - **Main file path:** `app.py`
   - **Python version:** `3.12`
   - **Dependencies:** automatically installed from `requirements.txt` (no `packages.txt` is required for standard Linux `x86_64` wheels, as `av` bundles its media libraries).
3. In **App Settings → Secrets**, add:

```toml
GEMINI_API_KEY = "your-gemini-api-key-here"
# Optional:
# GEMINI_MODELS = "gemini-3.5-flash-lite,gemini-3.6-flash"
```

---

## Demo Scenarios

All demo scenarios use anonymized synthetic Pakistani student profiles with relative dates resolved dynamically in `Asia/Karachi` time:

1. **Dinner vs Deadlines** (*Bilal Ahmed · Hostel Student, Lahore*): Rs. 3,000 for 5 days (Rs. 500/day essentials), two upcoming deadlines, comparing a Rs. 800 full dinner (Rs. 300 shortfall + deadline conflict), a Rs. 400 shorter dinner (Rs. 100 surplus, feasible), and postponement (Rs. 500 surplus).
2. **Lost Three Hours** (*Ayesha Tariq · Day Scholar, Islamabad*): Three hours lost to transit delays with a case study due tonight and statistics homework due tomorrow morning.
3. **Purchase vs Financial Survival** (*Hamza Raza · Freelancer Student, Karachi*): Evaluating Rs. 5,500 headphones against 10 days of living costs and Rs. 2,500 in reserved upcoming dues versus budget earphones or postponement.

---

## Testing

Automated tests run completely offline using mocked Gemini and Whisper dependencies plus Streamlit `AppTest` (zero live API calls):

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q
```

---

## Privacy, Limitations & Future Roadmap

### Privacy & Data Handling
- **Voice transcription:** English recordings are decoded in memory and transcribed on the application server using offline `faster-whisper` (`base`, CPU). Audio is never permanently stored on disk and never sent to Gemini or external speech APIs.
- **AI processing:** Only the final text explicitly submitted via **Analyze Decision** (or **Run AI Analysis**) is sent to the Gemini API.
- **Custom profiles & portable JSON:** Personal profiles live only in your active browser session (`st.session_state`) and are never written to the repository, server disk, or a shared database. Use **Download Profile** to save a local `unibalance_profile.json` copy (strictly versioned, Pydantic-validated, containing no API keys, audio, or AI responses) and **Load Profile** to restore it later. Because the exported JSON file contains your personal finances and schedule, keep it private.
- **Session isolation:** Custom profiles, transcripts, recordings, and decision results stay isolated in per-user `st.session_state` (only the read-only Whisper model resource is shared via `@st.cache_resource`).

### Current Limitations
- **Session-only persistence:** Without a login or database, closing or refreshing the browser session clears your in-memory custom profile unless you downloaded `unibalance_profile.json`.
- **English only:** Voice transcription and extraction currently target English input.
- **Greedy EDF scheduling:** Earliest Deadline First is exact for freely splittable tasks, but with non-splittable tasks or chunk constraints it acts as a fast deterministic heuristic rather than an NP-hard bin-packing solver; it reports unplaceable tasks honestly instead of fabricating feasibility.
- **Cloud voice latency & memory:** On constrained free-tier cloud containers (~1 GB RAM), the first voice transcription downloads and loads the `faster-whisper` `base` model on CPU; text input remains fully usable if Whisper is unavailable or memory-constrained.

### Future Roadmap
- Bilingual Urdu / Roman Urdu voice and text support.
- Calendar import (ICS / Google Calendar) and persistent user profiles with opt-in storage.
- Mobile companion API backed by the Streamlit-independent `core/` engine.
