# InsightForge AI

**From Project Idea to Data Science Insights.**

InsightForge AI is a Streamlit application that takes a project topic (e.g. "Customer churn prediction"),
plans the analysis, loads and profiles your CSV/XLSX data, helps you clean it with full approval and history,
runs automated EDA, explains findings with evidence-checked text, trains and fairly compares models, and
produces a PDF report plus a reproducible cleaning script.

It overlaps with many existing AutoML and automated-EDA tools and does not claim to be the first of its kind.
What it does differently:

1. **Cleaning you can replay.** Every fix is suggested, previewed (before/after statistics), approved or
   rejected, and undoable. Approved steps are exported as a standalone Python script; a test replays it on the
   original file and checks the output is byte-identical to the cleaned dataset (also available as a button).
2. **Evidence-checked insights.** The LLM only sees a computed *facts pack* (aggregates and column names, never
   raw rows unless you opt in). A number checker rejects any figure not found in the facts; after 2 failed
   regenerations the app falls back to template sentences. Without an LLM key you get the template insights.
3. **Leakage guard and honest model comparison.** ID-like columns, deterministic functions of the target and
   near-perfect associations are flagged and must be confirmed before training. Every comparison includes a
   baseline, repeated cross-validation (mean ± sd) and a held-out test set; when the top two models differ by
   less than one standard deviation the app says there is no clear winner and recommends the simpler model.

A measured evaluation of the platform itself are planned
(Phases 6 and 7) and are **not** implemented yet.

**Live demo:** [https://cs-video-courses-kptcknvme7ispsybtnwrem.streamlit.app/](https://cs-video-courses-kptcknvme7ispsybtnwrem.streamlit.app/)

## Quick start (Ubuntu, Python 3.11)

```bash
sudo apt-get install -y python3.11 python3.11-venv
git clone <https://github.com/ALIHATARIQ01/Insightforge-source> insightforge && cd insightforge
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt     # runtime + test tools (requirements.txt is runtime only)
cp .env.example .env                    # optional: add LLM keys
make check                              # ruff + mypy + pytest
make run                                # streamlit run app/main.py -> http://localhost:8501
```

No key and no internet are needed: the app runs in **no-LLM / demo mode** with a rule-based planner,
template insights and the bundled sample datasets (`sample_data/`, provenance and licenses in
`sample_data/README.md`). Set `INSIGHTFORGE_DEMO_MODE=true` to force this mode even when keys exist.

## Using a local Ollama model (free, offline, private)

```bash
curl -fsSL https://ollama.com/install.sh | sh     # or the installer from ollama.com
ollama pull llama3.2:3b                           # ~2 GB, runs on an 8 GB laptop (CPU is fine)
ollama serve                                      # skip if Ollama already runs as a service
```

Then put these lines in `.env` and restart `make run`:

```
OLLAMA_MODEL=llama3.2:3b
LLM_PROVIDERS=ollama
```

`phi4-mini` is a good alternative. Use **AI Insights → Test LLM connection** to check the setup. Small
local models sometimes write numbers that are not in the facts; the number checker then rejects the text and
the page says so ("LLM text failed the number check") and shows template insights instead.

## Using it

1. **New Project**: describe the topic (English, Urdu or Roman Urdu) and pick *Guided* (approve each stage)
   or *Automatic* (after you approve dataset, target and leakage exclusions, the rest runs end to end).
2. **Data Profiler**: upload a file or load a sample, check the loading report (encoding, delimiter, sheet,
   header row are detected and can be overridden), review the profile, confirm the target.
3. **Data Cleaning**: approve/reject suggestions, undo/redo, export CSV/XLSX (formula-injection safe,
   optional UTF-8 BOM) and `clean_data.py`; verify the script by replay.
4. **Auto-EDA**, **AI Insights**, **AutoML Studio**, **Reports** (PDF, cleaned data, script, model results
   CSV/JSON, PNG charts, ZIP bundle), **Project History** (open or delete projects with their files).

### Look and feel
EDA charts are grouped into tabs (Overview, Distributions, Categories, Relationships, Target, Data quality,
Time) and use the colourblind-checked "Forge" palette. AI Insights shows an insight feed you can filter by
kind, plus an **Ask your data** chat that answers only from the computed facts.

### Getting data: upload or download
On **Data Profiler** pick one of three tabs:
- **Upload CSV / XLSX**: your own file.
- **Get public data**: search **OpenML** or the **UCI ML Repository** by name or ID, paste a direct **https link**
  to a CSV/TSV/XLSX/ZIP/GZ file (GitHub file pages work), or search **Kaggle** with your own API token
  (`KAGGLE_API_TOKEN`, or `KAGGLE_USERNAME` + `KAGGLE_KEY`, in `.env`). The app downloads the file and runs it
  through exactly the same checks as an upload. The source, link, retrieval time and licence are recorded with
  the dataset. Only your search text is sent to the source.
- **Use a bundled sample**.

Safety rules for downloads: https only, the same size limit as uploads (checked while downloading), links that
point to local or private networks are refused (also after redirects), credentials are sent only to Kaggle's own
API host, and ZIP files are opened in memory with size and ratio limits. Always check the licence before you use
or share downloaded data.

## Configuration

All settings are environment variables (see `.env.example`). LLM backends: any OpenAI-compatible endpoint
(`LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`; documented default Google AI Studio Gemini Flash), a secondary
(`LLM2_*`, documented default Groq), optional Ollama (`OLLAMA_*`) and optional Anthropic
(`ANTHROPIC_API_KEY`, `ANTHROPIC_MODEL`, needs `pip install anthropic`). The adapter falls back across
providers on 429/5xx/timeouts with backoff and jitter, rate-limits with a token bucket, caches responses on
disk, enforces per-run call/token budgets and records provider and model in every run.

## Project layout

```
app/        Streamlit UI (main.py, nav.py, ui.py, views/)
core/       config, schemas, language, planner, loader, profiler, parsing, stats,
            cleaning_kernels, cleaner, exporter, workflow (state machine), service (orchestration)
engines/    eda, facts, numcheck, llm, insight, automl
reports/    charts (matplotlib PNG), pdf (ReportLab)
database/   SQLite with versioned migrations
discovery/  public dataset import: OpenML, UCI, direct links, Kaggle (optional)
eval/       platform evaluation (Phase 7, not started)
sample_data/ bundled demo datasets + generator
tests/      pytest + hypothesis + Streamlit AppTest
```

See `ARCHITECTURE.md` for design notes and `PROJECT_STATE.md` for status, decisions and known issues.

## Limitations (current)

- Offline Urdu/Roman Urdu handling is keyword-level only; full translation needs an LLM. The PDF cannot
  shape Arabic-script text.
- LLM integration is tested against mocked APIs only; no live provider was exercised during development.
- Clustering and time-series topics get a plan and EDA, but AutoML covers classification and regression only.
- Cancel in AutoML is cooperative (between cross-validation folds).
- Free hosting tiers have ~1 GB RAM: keep uploads well under the 50 MB cap there.
