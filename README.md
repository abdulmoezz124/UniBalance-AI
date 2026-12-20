# UniBalance AI

**See the consequences before you make the decision.**

[Open the Streamlit app](https://unibalance-ai.streamlit.app/) · [Source code](https://github.com/abdulmoezz124/UniBalance-AI)

A student gets back to the hostel at 4 PM with a quiz to prepare for, a programming assignment to finish and an invitation to play for two hours. Can everything fit before bedtime?

UniBalance AI turns a spoken or typed question into a plan the student can check. It schedules work around classes, travel, meals and sleep, then shows how a choice affects deadlines and the money left until the next allowance.

Built for the Pak Angels Generative & Agentic AI Training Program, Cohort 12 Mid-Hackathon.

## Try the Hostel Evening demo

Open **Try a Scenario** and choose **Hostel Evening**. The simulation runs in Python without a Gemini request.

The student rests until 5 PM, has dinner from 8:30 to 9:10 PM and goes to bed at 11:30 PM. That leaves 350 minutes for study and gaming. Quiz preparation needs 90 minutes before 10 PM. Programming needs 180 minutes before bed.

| Gaming time | Time left for work | Result |
| --- | ---: | --- |
| 2 hours | 230 min | 40 min short |
| 1 hour 20 min | 270 min | Fits exactly |
| 1 hour | 290 min | 20 min spare |

Select **Try Recommended 1h** to see where the work fits, then restore the original plan. The 20-minute buffer gives the student room for an interruption.

The other demo scenarios explore different trade-offs.

| Scenario | Decision |
| --- | --- |
| Dinner vs Deadlines | Can Bilal afford dinner and still meet two deadlines? With Rs. 3,000 for five days at Rs. 500 per day, an Rs. 800 dinner leaves a Rs. 300 shortfall. |
| Lost Three Hours | How can Ayesha recover after a transit delay with a case study due tonight and statistics homework due tomorrow? |
| Purchase vs Financial Survival | Can Hamza buy Rs. 5,500 headphones and cover ten days of living costs plus Rs. 2,500 in reserved payments? |

## Ask a question or record what happened

Record a short message in English and review the transcript, or type directly into the input box.

| What you enter | What to select | What happens |
| --- | --- | --- |
| “Can I spend Rs. 350 on lunch?” | **Analyze Decision** | Compares possible outcomes. The saved balance stays unchanged. |
| “I spent Rs. 350 on lunch.” | **Preview Update** | Shows the proposed expense. Review the amount and category, then confirm once to save. |
| A transport expense of Rs. 100 | **My Spending** → **Log Expense** | Adds a manual transaction to the same spending history. |

For a sample profile with Rs. 5,000, seven days of essentials at Rs. 600 per day and Rs. 300 reserved, the starting surplus is Rs. 500. After both expenses, **My Spending** shows two entries totaling Rs. 450. The account balance is Rs. 4,550 and the surplus is Rs. 50.

**Preview Update** handles one change at a time. You can also log an activity, create a task, change its priority, record study progress, add income or correct the balance. Check the preview before confirming.

## How planning works

1. **Capture the request.** The Streamlit server transcribes speech with faster-whisper on CPU. The student can correct the text before submitting it.
2. **Extract the constraints.** Gemini converts the request into structured fields. Pydantic validates the data. Missing details can be supplied through **Edit Assumptions**.
3. **Calculate a baseline.** Python expands recurring classes and commutes, protects fixed commitments and sleep, schedules tasks by earliest deadline and calculates the budget.
4. **Compare alternatives.** Gemini proposes three options. Python independently checks the time and cost claims. The app can request one revision and use a deterministic fallback where possible.
5. **Inspect and adjust.** Open **Verification Audit** to see why an option passed or failed. Change assumptions and recalculate locally without another Gemini request, or replan after losing time or money.

A verified option satisfies the modeled checks for the supplied inputs. Review estimated prices, durations and dates before relying on a recommendation. The scheduler does not guarantee an optimal arrangement for every fragmented day.

### Decision and update paths

```mermaid
flowchart TD
    V["Voice recording"] --> W["Server transcription"]
    W --> T["Editable text"]
    K["Typed input"] --> T
    T --> A["Analyze Decision"]
    T --> U["Preview Update"]
    U --> Q["Review proposed change"]
    Q -->|Confirm| S["Update profile and history"]
    A --> E["Gemini extracts details"]
    E --> B["Python calculates the baseline"]
    B --> G["Gemini proposes options"]
    G --> P["Python checks each option"]
    P -->|Verified| D["Show comparison and audit"]
    P -->|Repairable| R["One Gemini revision"]
    R --> H["Python checks again"]
    H -->|Verified| D
    H -->|Still invalid| F["Try a Python fallback"]
    F --> D
    D --> L["Edit assumptions or simulate a disruption"]
    L --> M["Recalculate in Python"]
    M --> D
```

The audit identifies proposal sources and explains rejections. For example, a meal can fit the budget while the proposed plan fails a time check. Compare the expected and proposed minutes before using that option.

## Everyday use

- **Today** shows the next action, productive time, pending workload, deadlines at risk and a priority matrix.
- **Weekly Timetable** supports recurring classes and commutes alongside one-off events. The weekday preset reserves 8:30 AM–3:30 PM for classes and 3:30–4 PM for transport, Monday through Friday.
- **My Activity & Insights** uses up to ten recent comparable logs. With at least three samples, it suggests the median duration rounded up to five minutes. The student decides whether to change the routine.
- **My Spending** groups expenses by category for today, the last seven days or the current month. Balance corrections are excluded from cash flow.

Times use Asia/Karachi (PKT). Weekly rules must start and end on the same day. If a meal overlaps a class, adjust the meal window or split the class around the break.

## Run locally

Use Git and Python 3.12. For a fresh checkout, run the commands for your operating system. For an existing checkout, start in the project root and reuse your virtual environment.

### Windows PowerShell

```powershell
git clone https://github.com/abdulmoezz124/UniBalance-AI.git
Set-Location UniBalance-AI
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### Linux or macOS

```bash
git clone https://github.com/abdulmoezz124/UniBalance-AI.git
cd UniBalance-AI
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Open [localhost:8501](http://localhost:8501) and try the Python-only demo without an API key. Microphone input requires browser permission. The first transcription may download the speech model and take longer. You can also type your request.

### Configure live AI

For local development, copy `.env.example` to `.env` if you do not already have a local configuration. Set `GEMINI_API_KEY` privately and restart Streamlit. The optional `GEMINI_MODELS` variable accepts a comma-separated list in priority order. The project's configured order is `gemini-3.5-flash-lite`, then `gemini-3.6-flash`. Live results depend on network access, model availability and quota.

For Streamlit Community Cloud, use the GitHub repository's `main` branch, entry point `app.py`, Python 3.12 and runtime dependencies in `requirements.txt`. Set the API key through the app's **Secrets** settings. Keep keys, `.env`, `.streamlit/secrets.toml`, virtual environments, model weights and personal backups out of Git.

## Test the build

Run the offline suite from the repository root in PowerShell.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q
```

The weekly timetable build passed 164 offline tests locally. To check a deployment, repeat the Hostel Evening demo and the two-expense example with a disposable profile. With **Remember me on this device** enabled, refresh the page and confirm that both entries appear exactly once. Check live Gemini access separately in **Verification Audit**.

## Privacy and storage

- Audio is processed on the machine running Streamlit. On the hosted app, that machine is the remote server. Decision analysis and update parsing can send submitted text and relevant planning context to Gemini. Use synthetic data for demonstrations.
- Enable **Remember me on this device** only in a trusted browser. Clearing browser data can erase the saved profile. Localhost and the hosted app use separate storage.
- Use **Download Backup** and **Restore Backup** to transfer a profile. The JSON 1.0 backup can include finances, schedules and activity history. Keep it private. The upload limit is 256 KB. Use **Forget This Device** to remove the browser copy.
- The app uses recorded activities and transactions. It has no automatic screen monitoring, bank connection or cross-device account sync.

## Technical overview

The app uses Python 3.12, Streamlit, Plotly, Pandas and Pydantic v2. The Gemini integration uses the `google-genai` SDK. Voice transcription uses `faster-whisper` with the base model on CPU in `int8` mode. Time calculations use integer minutes and financial calculations use whole Pakistani rupees.

| Path | Responsibility |
| --- | --- |
| `app.py` | Streamlit entry point |
| `core/schemas.py`, `core/profiles.py` | Input validation, profile data and JSON backups |
| `core/engine.py`, `core/verifier.py`, `core/agent.py` | Scheduling, cash forecasts, AI coordination, verification and recovery |
| `core/daily_planner.py`, `core/timetable.py` | Daily planning and expansion of weekly commitments into dated events |
| `core/voice_commands.py`, `core/behavior_learning.py`, `core/spending_analytics.py` | Update previews, routine suggestions and transaction summaries |
| `services/` | Gemini client, speech processing and browser storage |
| `ui/` | Dashboard, profile editor, voice input, charts and activity views |
| `data/` | Synthetic profiles and demo scenarios |
| `tests/` | Unit, regression and Streamlit AppTest coverage |

## Roadmap

Possible extensions include Urdu and Roman Urdu input, calendar import and a mobile companion. The current prototype targets English input in the browser.
