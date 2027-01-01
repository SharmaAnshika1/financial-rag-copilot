# Filings Copilot — Verifiable SEC Financial Research Agent

**Live Demo:** https://fin-research.streamlit.app/

Ask plain-English questions about **any US public company's SEC 10-K and 10-Q filings** and get verifiable answers with inline citations, direct `sec.gov` links, and number-checked interactive charts. **No sign-in, no shared database, and zero setup friction:** company search and live SEC XBRL financial panels work immediately without an API key, and each browser session maintains its own private, portable filing index.

> **Core architectural principle:** *Numbers come from structured SEC XBRL data (`companyfacts`); explanations come from official filing text (Hybrid RAG).* An LLM should never read a revenue figure out of a paragraph when the SEC publishes it as structured data — and every chart number is verified against tool outputs before rendering.

---

## Architecture

```mermaid
flowchart LR
    UI["Streamlit 4-View Workspace\nAsk · Key Figures · My Index · Settings"] -->|"Structured Data (No AI Key)"| XBRL["SEC EDGAR XBRL API\n(companyfacts + submissions)"]
    UI -->|"Session API Key\n(OpenAI / Anthropic / Gemini)"| AGENT["Multi-Step Tool-Calling Agent\n(Responses API / Messages / GenAI)"]
    AGENT -->|"get_financials"| XBRL
    AGENT -->|"calculate (Safe AST)"| CALC["Python AST Calculator"]
    AGENT -->|"search_filing"| IDX["Private Session Index (.json.gz)\nBGE-small (<480 tok) + BM25Okapi + RRF"]
    AGENT -->|"make_chart (Verified)"| CHART["Deterministic ECharts Builder\n+ View Data Table"]
    IDX -->|"On-Demand 10-K Parse\n(Items 1–15 + Tables)"| SEC["SEC EDGAR 10-K HTML"]
```

---

## Key Features (v3)

- **4-View Workspace & Multi-Chat Sessions:** Clean sidebar navigation across **Ask**, **Key figures**, **My index**, and **Settings**, supporting multiple named chats per session, persistent session API key/model widgets (`persist_state="session"`), saved-question recovery when an API key isn't entered yet, and a native light/dark theme (`backend/.streamlit/config.toml`).
- **Any US 10-K / 10-Q Filer On-Demand:** Searches SEC EDGAR's ~10,000+ company ticker-to-CIK directory with graceful handling for ETFs/funds (`SPY`) and foreign `20-F` filers (`TSM`), protected by a thread-safe rate limiter (`threading.Lock()`) and `SEC_CONTACT_EMAIL` header.
- **Trustworthy Structured Figures Before AI:** Displays Revenue, Gross Margin, Net Income, YoY deltas, a 3-year ECharts bar chart, and a 5-year annual table straight from SEC XBRL `companyfacts` — including 52-week fiscal-year collision handling (e.g., Johnson & Johnson's Jan 1 vs Dec 31 fiscal ends) and `"Not reported"` safety for banks (`JPM`).
- **Hardened Personal Index (Zero Database):** Parses real 10-K sections (`Item 1` through `Item 15`) while preserving financial tables, chunks strictly under **480 tokens using BGE-small's own tokenizer** (preventing silent 512-token truncation), embeds locally via `fastembed` (`BAAI/bge-small-en-v1.5`, 384-dim ONNX) at \$0 embedding cost, merges sample/uploaded `.json.gz` indexes without erasing existing filings, and enforces streaming 64 KB zip-bomb protection, `https://www.sec.gov/` URL allow-listing, chunk-count integrity checks, and plain-text snippet rendering.
- **Thinking-Model Compatible Multi-Provider Agent:** Uses official SDKs (**OpenAI Responses API**, **Anthropic Messages**, **Google GenAI** — no LiteLLM dependency) with a built-in **`Test connection`** tool-call check, safe provider error mapping (never leaks keys), plain-language step trace (`Got Tesla's reported figures`, `Searched Tesla's 10-K`, `Drew a chart`), clickable `st.popover` source chips (omitting internal RRF/rank jargon), **`Try again`** regeneration, follow-up pills, and strict citation verification (strips hallucinated brackets like `[99]`).
- **Number-Verified In-Chat Charts (`make_chart`):** Every numeric point in a bar or line chart is validated in Python against figures returned earlier in the same turn (preserving negative signs and `None` gaps, never substituting `0`), rendered deterministically via `st.echarts_chart` with accessible `alt` text, zoomed-axis disclosures, and a collapsible **`View data`** table.

---

## Verification & Evaluation (`backend/tests/` & `backend/eval/run_eval.py`)

### 1. Offline Automated Test Suite (`pytest`)
**21/21 offline tests passing** covering:
- J&J 52-week fiscal-year end collision & bank `"Not reported"` gross-margin fallbacks (`test_financials.py`)
- Citation verification (`[99]` stripping), safe AST math injection blocking, plain-language step recording, and nested Gemini tool schemas (`test_agent.py`)
- Valid bar/line ECharts generation, rejection of invented chart numbers, uneven lengths, `None` preservation, and negative-value handling (`test_charts.py`)
- Streaming zip-bomb rejection, `https://www.sec.gov/` URL validation, chunk-count verification, BGE `<480`-token chunking, and non-destructive `merge_index()` (`test_personal_index.py`)
- Short table figure preservation and `Item 9B–15` section splitting (`test_sec_text.py`)

### 2. Retrieval Benchmark (`backend/eval/results.json`)
Evaluated offline across **3 full un-truncated SEC 10-K filings (`TSLA`, `RIVN`, `AAPL` — 618 chunks, max 441 BGE tokens)** on **18 tightened queries** spanning semantic, exact-lexical, and hybrid phrasing:

| Retrieval Method | Hit Rate@5 | Overall MRR@5 | Semantic MRR | Lexical MRR | Hybrid-Query MRR |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Dense Vector (`BAAI/bge-small-en-v1.5`) | 94.4% | 0.875 | 0.875 | 0.833 | 1.000 |
| Sparse Keyword (`BM25Okapi`) | 94.4% | 0.917 | 0.917 | 0.889 | 1.000 |
| **Hybrid Search (Vector + BM25 + RRF)** | **94.4%** | **0.944** | **1.000** | **0.889** | **1.000** |

**Key Retrieval Finding:** Switching from `tiktoken` to BGE-small's own tokenizer (`<= 480` tokens) eliminated silent embedding truncation and lifted **Hybrid RRF MRR@5 to `0.944`** (`+6.9 pts` over Dense Vector alone and `+2.7 pts` over BM25 alone, reaching `1.000` on semantic and hybrid queries).

### 3. 30-Question Agent Evaluation Suite
`backend/eval/run_eval.py` includes **30 structured agent test cases** across 6 categories (`figures_and_growth`: 8, `reasons_and_risks`: 7, `comparing_companies`: 4, `follow_ups`: 4, `charts`: 4, `should_decline`: 3), with support for running all 30 on a primary model plus an 8-question cross-provider check across OpenAI, Anthropic, and Gemini while logging run timestamp, latency, and token usage to `backend/eval/results.json`.

---

## Project Structure

```text
financial-rag-copilot/
├── backend/
│   ├── streamlit_app.py                  # Clean 25-line workspace router entrypoint
│   ├── .streamlit/config.toml            # Native light/dark theme & typography
│   ├── requirements.txt                  # Exact pinned dependencies for Streamlit Cloud
│   ├── pyproject.toml & uv.lock          # Locked uv environment + pytest config
│   ├── data/sample_index.json.gz         # Pre-built 0.87 MB BGE sample index (TSLA, RIVN, AAPL)
│   ├── ui/
│   │   ├── state.py                      # Multi-chat session state & shared public SEC caches
│   │   ├── sidebar.py                    # Workspace navigation & session chat list
│   │   ├── ask.py                        # Chat screen, user bubbles, popover sources, charts, Try again
│   │   ├── figures.py                    # Zero-key SEC XBRL KPIs, 3-yr chart & 5-yr table
│   │   ├── index_view.py                 # On-demand indexing, mergeable uploads & on-demand download
│   │   └── settings.py                   # Persistent session API key, model picker & tool test
│   ├── app/services/
│   │   ├── sec.py                        # Thread-safe SEC EDGAR client, CIK search & 10-K validation
│   │   ├── financials.py                 # SEC XBRL companyfacts parser (52-week FY safe)
│   │   ├── sec_text.py                   # Full 10-K HTML/table cleaner & Item 1–15 splitter
│   │   ├── embeddings.py                 # Local ONNX BGE-small embedder + native tokenizer
│   │   ├── personal_index.py             # Session index, streaming zip-bomb guard, merge & Hybrid RRF
│   │   ├── charts.py                     # Anti-hallucination chart validator & ECharts builder
│   │   ├── llm.py                        # Multi-provider adapter (OpenAI/Anthropic/Gemini) + tool test
│   │   └── agent.py                      # Multi-step tool loop, plain labels, citations & AST calculator
│   ├── tests/                            # 21 offline pytest unit tests
│   └── eval/
│       ├── run_eval.py                   # 18-query retrieval + 30-question multi-provider agent eval
│       └── results.json                  # Recorded benchmark output
├── .env.example
└── README.md
```

---

## Run Locally (Zero Database Required)

```bash
cd backend
uv sync
uv run streamlit run streamlit_app.py
```

Open `http://localhost:8501`:
1. Browse **Key figures** for any US company (`TSLA`, `RIVN`, `AAPL`, `JNJ`, `JPM`, `NVDA`) — works immediately with **no API key**.
2. Open **My index** and click **`Add sample index (TSLA, RIVN, AAPL)`** (or index any company's 10-K on demand).
3. Open **Settings**, enter your OpenAI, Anthropic, or Gemini API key *(stays strictly in your browser session)*, click **`Test connection`**, and ask questions or request verified charts in **Ask**!

### Run Tests & Benchmarks
```bash
cd backend
uv run pytest -v                                        # 21 offline unit tests
uv run python -m eval.run_eval --retrieval-only         # 18-query offline retrieval benchmark
uv run python -m eval.run_eval --model openai/gpt-6-luna  # Full 30-question live agent eval (uses .env keys)
```

### Deploy on Streamlit Community Cloud (1 App, Free)
1. Connect this repository on [share.streamlit.io](https://share.streamlit.io).
2. Set **Branch** to `main` and **Main file path** to `backend/streamlit_app.py`.
3. Add **only** `SEC_CONTACT_EMAIL = "your-email@example.com"` in Streamlit Cloud **Secrets** (no database or LLM API keys needed — visitors bring their own session key).

---

## Known Limits

- **US 10-K / 10-Q filers only:** Foreign `20-F` filers (e.g., `TSM`), ETFs, and mutual funds (e.g., `SPY`) are detected and explained gracefully rather than forced through a broken parser.
- **No live prices or investment advice:** Figures reflect official SEC periodic filings, not real-time stock quotes; the agent declines share-price predictions and buy/sell/hold recommendations.
- **Session-scoped privacy:** Because there is no central database, refreshing or closing the browser tab clears chats, API keys, and any personal index that hasn't been downloaded as `.json.gz`.
- **On-demand CPU indexing:** The first text search on a brand-new company downloads and embeds its full 10-K locally (~30–60s on CPU); subsequent questions in the session reuse the index instantly.

---

*Information from SEC filings. Not investment advice.*
