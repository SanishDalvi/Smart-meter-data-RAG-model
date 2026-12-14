# Energy Domain RAG Assistant

A clean, modular, framework-free **Retrieval-Augmented Generation (RAG)** project built with pure Python, Pandas, SentenceTransformers, FAISS, and a resilient multi-provider LLM router (**Groq -> OpenRouter**, with optional Gemini fallback).

This project combines **structured smart-meter electricity data (`112` daily files + `32` half-hourly files covering `5,558` customers and `2,583,110` daily records)** with **unstructured appliance energy-conservation guidelines (`.txt`)** using a **Deploy-Ready Hybrid RAG** design:

1. **FAISS Semantic Store (~9.5 MB):** Embeds all `5,558` customer profiles, `112` block summaries, yearly/peak-hour/weekday trends, and `27` `[TXT]` conservation/reference chunks (`5,707` vectors total).
2. **Deployable Summary DB (`vector_store/energy_summary.db`, ~23.1 MB):** Pre-aggregated SQLite tables (`customer_summary`, `117,120` `monthly_summary` rows, `38,352` `hourly_profile` rows, `block_summary`, `yearly_summary`) — small enough to push directly to GitHub and run on free cloud tiers.
3. **Full Local Daily DB (`vector_store/energy_records.db`, gitignored):** Stores all `2,583,110` daily rows locally for single-day lookups (`YYYY-MM-DD`).

---

## Architecture Flow

```text
Data/energy.txt + energy_guide.txt ──► Clean + 500-char chunks ──────► [TXT] chunks ─┐
                                                                                     ├──► FAISS (5,707 vectors)
Data/halfhourly_dataset_cleaned/*.csv (32 files, ~48.3M rows)                        │
  + Data/cleaned_daily_dataset/*.csv (112 files) ──► Summaries & monthly/hourly ─────┤
                                └──────────────────► Deployable energy_summary.db ───┘ (~23.1 MB)
                                └──────────────────► Local energy_records.db (2.58M daily rows)
                                                                              │
User Query ──► Hybrid Retrieval (SQLite month/hour/date + FAISS top-K) ───────▼
                                                                  Grounded Prompt ──► Groq / OpenRouter LLM
```

## Project Structure

```text
LLM(RAG)/
├── Data/
│   ├── energy.txt                   # Unstructured energy conservation tips
│   ├── energy_guide.txt             # Curated kW/kWh, LED, standby & peak-hour guide
│   ├── cleaned_daily_dataset/       # 112 daily smart-meter CSV blocks (gitignored)
│   └── halfhourly_dataset_cleaned/  # 32 half-hourly smart-meter CSV blocks (gitignored)
├── src/
│   ├── __init__.py
│   ├── data_processor.py            # Text cleaning/chunking, unified daily+halfhourly DBs
│   └── rag_engine.py                # Hybrid FAISS + SQLite retrieval, multi-LLM router, CLI
├── tests/
│   └── test_rag.py                  # Unit, date-format, monthly & retrieval tests
├── vector_store/
│   ├── energy.index                 # Persisted FAISS IndexFlatL2 (~8.35 MB)
│   ├── chunks.pkl                   # 5,707 tagged [TXT]/[CSV] text chunks (~1.19 MB)
│   ├── energy_summary.db            # Deployable monthly/hourly/customer SQLite DB (~23.07 MB)
│   ├── energy_records.db            # Full 2.58M daily-row SQLite DB (gitignored)
│   └── metadata.json                # Index metadata and customer/row counts
├── web/
│   ├── index.html                   # Overview landing page & 24-hour load telemetry
│   ├── chatbot.html                 # ChatGPT-style Chatbot with ReactBits PromptBar
│   ├── samples.html                 # Pandas df.head() corpus showcase
│   ├── styles.css                   # Vercel hairline + transparent glass styling
│   ├── reactbits.js                 # Waves, GlassSurface, BlurText, CountUp, Magnet
│   ├── prompt-bar.js                # Interactive @ sources & / commands prompt bar
│   ├── rag-data.js                  # Sample DataFrames & live /ask API client
│   └── app.js                       # Lenis + GSAP + multipage controller
├── api.py                           # Unified FastAPI server + static web hosting
├── build_index.py                   # One-time local/Colab Hybrid RAG builder
├── Dockerfile                       # Deploy-ready container (pre-caches MiniLM for HF/Render)
├── render.yaml                      # One-click Render Web Service blueprint
├── .dockerignore
├── requirements.txt
├── .env.example
└── .gitignore
```

---

## Local Setup & Testing (Phase 1: Core RAG Engine)

### 1. Create a virtual environment and install dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Configure API Keys (Safe & Free Tier Friendly)
Copy `.env.example` to `.env` and add your **Groq** and/or **OpenRouter** API key (Gemini fallback remains **disabled by default** so your Gemini key is never exposed or consumed unintentionally):
```powershell
Copy-Item .env.example .env
```

### 3. Build the FAISS Vector Store (or Rebuild in Google Colab)
Locally:
```powershell
.\.venv\Scripts\python.exe build_index.py
```

In Google Colab (optional — great for fast GPU embedding across all 5,558 customers):
```bash
pip install -r requirements.txt
python build_index.py --data-dir /content/Data --no-sqlite
```

### 4. Test Retrieval & Chat in the Terminal
Test pure FAISS vector retrieval (no API key needed):
```powershell
.\.venv\Scripts\python.exe -m src.rag_engine --retrieve-only
```

Test full RAG answers with Groq / OpenRouter:
```powershell
.\.venv\Scripts\python.exe -m src.rag_engine
```

Run automated tests:
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

---

## Web App & Live Deployment (FastAPI + Static Web UI, No Docker Needed)

Run the full-stack application (UI + `/ask` + `/health`) locally with one command:
```powershell
.\.venv\Scripts\python.exe api.py
```
Then open `http://127.0.0.1:8000` (Overview), `http://127.0.0.1:8000/chatbot.html` (Chatbot), and `http://127.0.0.1:8000/samples.html` (Data Sample).

Deploy for **free with no credit card and no Docker** on **Render** (`runtime: python`, ~148 MB runtime RAM using the committed ~32.6 MB `vector_store/`):
- **Build Command:** `pip install -r requirements.txt`
- **Start Command:** `uvicorn api:app --host 0.0.0.0 --port $PORT`
- **Environment Variables:** `GROQ_API_KEY`, optional `OPENROUTER_API_KEY`, `PYTHON_VERSION=3.11.11`

