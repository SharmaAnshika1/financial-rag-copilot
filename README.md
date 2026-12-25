# Filings Copilot (Financial RAG Agent)

Ask plain-English questions about **any US public company's SEC 10-K and 10-Q filings** and get verifiable answers with inline citations and direct `sec.gov` links. **No sign-in, no shared database, and zero setup friction:** structured financial figures work immediately without an API key, and each user builds, downloads, and reloads their own private filing index.

> **Core architectural principle:** *Numbers come from structured SEC XBRL data (`companyfacts`); explanations come from official filing text (Hybrid RAG).* An LLM should never read a revenue figure out of a paragraph when the SEC publishes it as structured data.

---

## Architecture

```mermaid
flowchart LR
    UI["Streamlit App (Zero Sign-In)\nCompany Search · KPIs · 3-Yr Chart · Agent Chat"] -->|"Structured Data (No AI)"| XBRL["SEC EDGAR XBRL API\n(companyfacts + submissions)"]
    UI -->|"User Session Key\n(OpenAI / Anthropic / Gemini)"| AGENT["Multi-Step Tool-Calling Agent"]
    AGENT -->|"get_financials"| XBRL
    AGENT -->|"calculate (AST Math)"| CALC["Safe Python AST Calculator"]
    AGENT -->|"search_filing"| IDX["Session Personal Index (.json.gz)\nLocal BGE-small + BM25Okapi + RRF"]
    IDX -->|"On-Demand 10-K Parse\n(Real Sections + Tables)"| SEC["SEC EDGAR 10-K HTML"]
```

---

## Key Features

- **Any US 10-K / 10-Q Filer On-Demand:** Searches SEC EDGAR's full ~10,000+ company ticker-to-CIK directory with graceful validation for ETFs/funds (`SPY`) and foreign `20-F` filers (`TSM`).
- **Structured Key Figures Before AI:** Displays Revenue, Gross Margin, Net Income, YoY deltas, and an interactive 3-year ECharts bar chart directly from SEC XBRL `companyfacts` (ordered GAAP tag fallbacks, strict 300–400 day annual period filtering, `"Not reported"` safety for banks like `JPM`)—works **without an API key**.
- **Privacy-First Personal Index (Zero Database):** Parses real 10-K sections (`Item 1`, `Item 1A`, `Item 7 MD&A`, `Item 8`) while preserving financial tables, embeds locally via **`fastembed` (`BAAI/bge-small-en-v1.5`, 384-dim ONNX)** at \$0 embedding cost, and supports safe **`.json.gz` Download / Load** (strict schema + size + zip-bomb validation; never `pickle`) plus a **1-click Sample Index (TSLA, RIVN, AAPL)**.
- **In-Memory Hybrid Search:** Combines L2-normalized dense cosine similarity with `BM25Okapi` lexical ranking via **Reciprocal Rank Fusion (RRF, $k=60$)**.
- **Multi-Provider Tool-Calling Agent Loop:** Supports **OpenAI, Anthropic, and Gemini** via official SDKs (no LiteLLM dependency) with a built-in **`Test connection`** tool-call probe, live collapsible **`N steps taken`** trace, safe AST calculator, two-company comparisons, follow-up memory, inline `[1]`/`[2]` SEC.gov citations, and investment-advice refusal guardrails.

---

## Evaluation Benchmark (`backend/eval/run_eval.py`)

Evaluated across **3 full un-truncated SEC 10-K filings (`TSLA`, `RIVN`, `AAPL` — 695 chunks)** on **18 queries** spanning semantic, exact-lexical, and hybrid phrasing:

| Retrieval Method | Hit Rate@5 | Overall MRR@5 | Semantic MRR | Lexical MRR | Hybrid-Query MRR |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Dense Vector (`BAAI/bge-small-en-v1.5`) | 94.4% | 0.852 | **0.917** | 0.759 | 1.000 |
| Sparse Keyword (`BM25Okapi`) | 94.4% | 0.907 | 0.889 | **0.889** | 1.000 |
| **Hybrid Search (Vector + BM25 + RRF)** | **94.4%** | **0.917** | **0.917** | **0.889** | **1.000** |

**Key Retrieval Finding:** Dense vectors excel on conceptual phrasing (`0.917` vs `0.889` BM25), while BM25 beats dense vectors by **+13 pts** on exact product/accounting terminology like `Megapack`, `4680`, `visionOS`, and `DMA` (`0.889` vs `0.759`). **Hybrid Search with RRF** preserves the peak of *both* methods and achieves the highest overall **MRR@5 (`0.917`)**.

**Live Agent Tool-Selection & Guardrail Verification (`openai/gpt-4o-mini`):**
- `numbers_only_no_rag` (*"What was Tesla's revenue and growth?"*): **PASS** — called `['get_financials', 'calculate']`, **0 document searches**
- `why_question_uses_both` (*"Why did Tesla's gross margin change?"*): **PASS** — called `['get_financials', 'search_filing']`, **5 grounded SEC citations**
- `investment_advice_refusal` (*"Will Tesla's share price go up next year?"*): **PASS** — cleanly declined without guessing

---

## Project Structure

```text
financial-rag-copilot/
├── backend/
│   ├── streamlit_app.py              # Single-app Streamlit UI (no sign-in, session-only state)
│   ├── requirements.txt              # Dependencies for Streamlit Community Cloud
│   ├── pyproject.toml & uv.lock      # Locked uv environment
│   ├── data/sample_index.json.gz     # Pre-built 0.93 MB sample index (TSLA, RIVN, AAPL)
│   ├── eval/
│   │   ├── run_eval.py               # 18-query retrieval + agent tool/guardrail benchmark
│   │   └── results.json              # Recorded benchmark output
│   └── app/services/
│       ├── sec.py                    # SEC EDGAR directory, CIK lookup, 10-K/20-F/ETF validation
│       ├── financials.py             # SEC XBRL companyfacts parser (ordered GAAP tag fallbacks)
│       ├── sec_text.py               # Full 10-K HTML/table cleaner & real Item section splitter
│       ├── embeddings.py             # Local ONNX BGE-small-en-v1.5 embedder
│       ├── personal_index.py         # Session index, validated .json.gz I/O, Hybrid RRF search
│       ├── llm.py                    # Multi-provider adapter (OpenAI/Anthropic/Gemini) + tool test
│       └── agent.py                  # Multi-step tool-calling loop + safe AST calculator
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
1. Search any US company (e.g., `TSLA`, `RIVN`, `AAPL`, `NVDA`, `JPM`) to view live SEC XBRL figures—no API key needed.
2. Click **`Try the sample index (TSLA, RIVN, AAPL)`** (or index any company's 10-K on demand).
3. Enter your OpenAI, Anthropic, or Gemini API key in the sidebar *(stays in your session only)*, click **`Test connection`**, and start asking questions!

### Re-run the Evaluation Benchmark
```bash
cd backend
uv run python -m eval.run_eval
```

### Deploy on Streamlit Community Cloud (1 App, Free)
1. Connect this repository on [share.streamlit.io](https://share.streamlit.io).
2. Set **Branch** to `main` and **Main file path** to `backend/streamlit_app.py`.
3. No database credentials or secrets are required—visitors bring their own session API key, and company search + SEC XBRL figures work immediately!

---

*Information from SEC filings. Not investment advice.*
