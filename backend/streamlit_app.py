from pathlib import Path
import uuid

import pandas as pd
import streamlit as st

from app.services.agent import run_agent
from app.services.embeddings import LocalEmbedder
from app.services.financials import (
    CompanyFinancials,
    fetch_company_financials,
    format_currency,
    format_margin_delta,
    format_percent,
    format_yoy_change,
)
from app.services.llm import SUGGESTED_MODELS, format_provider_error, test_tool_calling
from app.services.personal_index import (
    PersonalIndex,
    index_company_filing,
    serialize_index,
    validate_and_load_index,
)
from app.services.sec import (
    CompanyProfile,
    CompanyRecord,
    fetch_company_directory,
    fetch_company_profile,
    search_companies,
)

SAMPLE_INDEX_PATH = Path(__file__).resolve().parent / "data" / "sample_index.json.gz"

st.set_page_config(
    page_title="Filings copilot",
    layout="wide",
)
@st.cache_data(ttl=86400)
def get_sec_directory() -> list[CompanyRecord]:
    """Cached 24h: public SEC list of all US tickers and CIKs."""
    return fetch_company_directory()


@st.cache_data(ttl=3600)
def get_company_profile(cik: str, ticker: str, name: str) -> CompanyProfile:
    """Cached 1h: public SEC submission metadata & 10-K eligibility."""
    return fetch_company_profile(cik, ticker, name)


@st.cache_data(ttl=3600)
def get_company_financials(cik: str) -> CompanyFinancials:
    """Cached 1h: public SEC XBRL structured financials (no AI involved)."""
    return fetch_company_financials(cik, years=5)


@st.cache_resource
def get_embedder() -> LocalEmbedder:
    """Shared read-only local ONNX embedding model (BAAI/bge-small-en-v1.5)."""
    return LocalEmbedder()


# --- UI Rendering Helpers ---
def render_key_figures(profile: CompanyProfile) -> None:
    """Render structured SEC KPI cards and 3-year revenue bar chart."""
    try:
        fin = get_company_financials(profile.cik)
    except Exception as exc:
        st.warning(f"Could not load SEC XBRL figures: {exc}")
        return

    if not fin.annual:
        st.info("No structured annual XBRL figures were found for this company.")
        return

    latest = fin.annual[-1]
    prev = fin.annual[-2] if len(fin.annual) >= 2 else None

    col_rev, col_gm, col_ni = st.columns(3)
    with col_rev:
        st.metric(
            label=f"Revenue, FY{latest.fiscal_year} (ended {latest.period_end})",
            value=format_currency(latest.revenue),
            delta=format_yoy_change(latest.revenue, prev.revenue if prev else None),
            border=True,
        )
    with col_gm:
        st.metric(
            label="Gross margin",
            value=format_percent(latest.gross_margin),
            delta=format_margin_delta(latest.gross_margin, prev.gross_margin if prev else None),
            border=True,
        )
    with col_ni:
        st.metric(
            label="Net income",
            value=format_currency(latest.net_income),
            delta=format_yoy_change(latest.net_income, prev.net_income if prev else None),
            border=True,
        )

    rev_rows = [
        {
            "period": f"FY{row.fiscal_year} ({row.period_end})",
            "revenue_b": round(row.revenue / 1e9, 2),
        }
        for row in fin.annual[-3:]
        if row.revenue is not None
    ]
    if len(rev_rows) >= 2:
        rev_df = pd.DataFrame(rev_rows)
        first_fy, last_fy = rev_rows[0]["period"], rev_rows[-1]["period"]
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis", "valueFormatter": "$%.2fB"},
                "grid": {"left": 140, "right": 75, "top": 12, "bottom": 12},
                "dataset": {"source": rev_df},
                "xAxis": {"type": "value", "show": False},
                "yAxis": {"type": "category"},
                "series": [
                    {
                        "type": "bar",
                        "barWidth": 20,
                        "encode": {"x": "revenue_b", "y": "period"},
                        "label": {"show": True, "position": "right", "formatter": "$%.2fB"},
                    }
                ],
            },
            height=60 + 36 * len(rev_rows),
            alt=f"{profile.name} annual revenue in billions from {first_fy} to {last_fy}",
        )


def render_citations(citations: list[dict]) -> None:
    if not citations:
        return
    with st.expander(f"Sources ({len(citations)})", icon=":material/menu_book:"):
        for c in citations:
            with st.container(border=True):
                sec_link = f" · [Open on SEC.gov]({c['url']})" if c.get("url") else ""
                period = f"ended {c['report_date']}" if c.get("report_date") else f"FY{c['fiscal_year']}"
                st.markdown(
                    f"**[{c['source_number']}] {c['ticker']} — {c['company_name']}** "
                    f"(`{c['filing_type']}, {period}`){sec_link}"
                )
                if c.get("rrf_score") is not None:
                    st.caption(
                        f"Section: {c.get('section') or 'Filing Text'}  |  "
                        f"RRF score: {c['rrf_score']}  |  "
                        f"Vector rank: {c['vector_rank']}  |  "
                        f"BM25 rank: {c.get('bm25_rank')}"
                    )
                else:
                    st.caption(f"Source: {c.get('section') or 'SEC XBRL Company Facts'}")
                # Render passages as plain text (never Markdown) to prevent link/HTML injection
                st.text(c["snippet"])


def company_suggestions(ticker: str, name: str) -> dict[str, str]:
    peer = "RIVN" if ticker.upper() == "TSLA" else ("MSFT" if ticker.upper() == "AAPL" else "NVDA")
    return {
        f":material/show_chart: How fast did {ticker} revenue grow?": (
            f"What was {name}'s revenue in the last two fiscal years, and how fast did it grow?"
        ),
        f":material/trending_up: Why did {ticker}'s margins change?": (
            f"Why did {name}'s gross margin change last year? Give exact figures and reasons from the 10-K."
        ),
        f":material/compare_arrows: Compare {ticker} with {peer}": (
            f"Compare {ticker}'s latest annual revenue, growth, and gross margin with {peer}."
        ),
        ":material/block: Next year's share price?": (
            f"Will {name}'s share price rise next year? Should I buy it?"
        ),
    }


def render_agent_steps(steps: list[dict], elapsed: float | None = None) -> None:
    if not steps:
        return
    n = len(steps)
    sec_note = f" · {elapsed:.1f}s" if elapsed is not None else ""
    label = f"{n} step{'s' if n != 1 else ''} taken{sec_note}"
    with st.status(label, type="compact", state="complete"):
        for step in steps:
            with st.status(step["label"], type="step", state="complete"):
                st.markdown(step["detail"])


def mark_index_downloaded() -> None:
    st.session_state.personal_index.downloaded = True


# --- Initialize Session-Only State (Private to This User's Browser Session) ---
st.session_state.setdefault("messages", [])
st.session_state.setdefault("api_key", "")
st.session_state.setdefault("model_id", SUGGESTED_MODELS[0])
st.session_state.setdefault(
    "selected_company",
    {"cik": "0001318605", "ticker": "TSLA", "name": "Tesla, Inc."},
)
st.session_state.setdefault("personal_index", PersonalIndex())

personal_index: PersonalIndex = st.session_state.personal_index


# --- Sidebar: Brand, AI Model & Personal Index ---
with st.sidebar:
    st.header("Filings copilot")
    st.caption("Ask any US company's SEC filings")

    if st.button("New chat", icon=":material/edit_square:", width="stretch"):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.subheader("AI model")

    st.text_input(
        "API key",
        type="password",
        placeholder="Your provider's key",
        key="api_key",
        help="Used only for your current browser session. Never saved to disk or index files.",
    )
    st.caption("Stays in this session only.")

    st.selectbox(
        "Model",
        options=SUGGESTED_MODELS,
        accept_new_options=True,
        key="model_id",
        help="Pick a tested model or type any 'provider/model' ID.",
    )

    if st.button("Test connection", icon=":material/bolt:", width="stretch"):
        with st.spinner("Sending a small tool-calling test request..."):
            ok, msg = test_tool_calling(st.session_state.model_id, st.session_state.api_key)
        if ok:
            st.success(msg)
        else:
            st.error(msg)

    st.divider()
    st.subheader("My index")

    if not personal_index.filings:
        st.caption("Empty. Filings are added automatically when you ask about them, or index one below.")
    else:
        for f in personal_index.filings:
            st.markdown(
                f"- **{f.ticker}** · `{f.form}`, ended `{f.report_date}` ({f.chunk_count} chunks)"
            )
        if personal_index.downloaded:
            st.caption("Downloaded. You can load it again after a refresh.")
        else:
            st.caption("Not downloaded yet. A page refresh will clear it.")

    # Download portable personal index (.json.gz)
    if personal_index.filings:
        index_bytes = serialize_index(personal_index)
        st.download_button(
            "Download my index",
            data=index_bytes,
            file_name="filings_copilot_index.json.gz",
            mime="application/gzip",
            icon=":material/download:",
            width="stretch",
            on_click=mark_index_downloaded,
        )

    # Load a previously downloaded personal index safely
    uploaded = st.file_uploader(
        "Load an index (.json.gz)",
        type=["gz", "json"],
        key="index_uploader",
    )
    if uploaded is not None:
        file_token = f"{uploaded.name}:{uploaded.size}"
        if st.session_state.get("last_loaded_upload") != file_token:
            try:
                loaded_idx = validate_and_load_index(uploaded.getvalue())
                st.session_state.personal_index = loaded_idx
                st.session_state.last_loaded_upload = file_token
                st.success(f"Loaded {len(loaded_idx.filings)} filing(s) ({len(loaded_idx.chunks)} chunks).")
                st.rerun()
            except ValueError as exc:
                st.error(str(exc), title="Invalid index file")

    if SAMPLE_INDEX_PATH.exists():
        if st.button(
            "Try the sample index (TSLA, RIVN, AAPL)",
            icon=":material/auto_awesome:",
            width="stretch",
        ):
            try:
                st.session_state.personal_index = validate_and_load_index(
                    SAMPLE_INDEX_PATH.read_bytes()
                )
                st.rerun()
            except ValueError as exc:
                st.error(str(exc), title="Could not load sample index")

    if personal_index.filings:
        if st.button("Clear index", icon=":material/delete:", width="stretch"):
            st.session_state.personal_index = PersonalIndex()
            st.session_state.pop("last_loaded_upload", None)
            st.rerun()


# --- Main Area: Company Search + Structured Key Figures + Chat ---
st.title("Filings copilot")
st.caption("Numbers come from SEC XBRL data; explanations come from official filing text.")

directory = get_sec_directory()
search_query = st.text_input(
    "Company name or ticker",
    placeholder="Search, for example Apple, Tesla, NVDA, Rivian, SPY, or TSM",
)

if search_query.strip():
    matches = search_companies(search_query, directory, limit=8)
    if not matches:
        st.info(f"No SEC issuer found matching '{search_query}'.")
    else:
        labels = [f"{m.ticker} — {m.name} (CIK {m.cik})" for m in matches]
        chosen_idx = st.selectbox(
            "Select a company",
            options=range(len(matches)),
            format_func=lambda i: labels[i],
        )
        chosen = matches[chosen_idx]
        st.session_state.selected_company = {
            "cik": chosen.cik,
            "ticker": chosen.ticker,
            "name": chosen.name,
        }

active = st.session_state.selected_company
profile = get_company_profile(active["cik"], active["ticker"], active["name"])

with st.container(border=True):
    if profile.status == "ok" and profile.latest_10k:
        f10k = profile.latest_10k
        col_title, col_action = st.columns([3, 1], vertical_alignment="bottom")
        with col_title:
            st.subheader(profile.name)
            st.markdown(
                f"**{profile.ticker}** · CIK `{profile.cik}` · "
                f"year ended `{f10k['report_date']}` · "
                f"[Latest 10-K on SEC.gov]({f10k['url']})"
            )
        with col_action:
            already_indexed = personal_index.has_filing(profile.cik, f10k["accession_number"])
            btn_label = "Indexed in My index" if already_indexed else f"Index {profile.ticker} 10-K"
            if st.button(
                btn_label,
                icon=":material/check_circle:" if already_indexed else ":material/library_add:",
                disabled=already_indexed,
                width="stretch",
            ):
                prog = st.progress(0.05, text=f"Preparing {profile.ticker} 10-K...")
                try:
                    embedder = get_embedder()
                    filing, _ = index_company_filing(
                        personal_index,
                        profile,
                        embedder,
                        progress_cb=lambda msg, pct: prog.progress(pct, text=msg),
                    )
                    prog.empty()
                    st.success(
                        f"Added {filing.ticker} 10-K ({filing.chunk_count} chunks) to My index. "
                        "Use 'Download my index' in the sidebar to keep a copy."
                    )
                    st.rerun()
                except Exception as exc:
                    prog.empty()
                    st.error(f"Could not index {profile.ticker}: {exc}")

        if profile.latest_10q and profile.latest_10q["filing_date"] > f10k["filing_date"]:
            f10q = profile.latest_10q
            st.caption(
                f"Newer quarterly filing available: [Latest 10-Q ({f10q['report_date']})]({f10q['url']})"
            )

        render_key_figures(profile)
    else:
        st.subheader(f"{profile.name} ({profile.ticker})")
        st.warning(profile.status_message, title="Not a US 10-K filer")


# --- Conversation ---
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant":
            render_agent_steps(msg.get("steps", []), msg.get("elapsed"))
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            render_citations(msg.get("citations", []))

prompt = st.chat_input(
    f"Ask about {profile.ticker}'s SEC filings...",
    submit_mode="disable",
)
st.caption("Information from SEC filings. Not investment advice.")

if not st.session_state.messages and profile.status == "ok":
    suggestions = company_suggestions(profile.ticker, profile.name)
    suggestions_slot = st.empty()
    picked = suggestions_slot.pills(
        "Suggested questions",
        list(suggestions.keys()),
        label_visibility="collapsed",
        key=f"suggestions_{profile.ticker}",
    )
    if picked:
        prompt = suggestions[picked]
    if prompt:
        suggestions_slot.empty()

if prompt:
    if not st.session_state.api_key.strip():
        st.warning(
            "Add an API key in the left sidebar to ask questions.",
            title="API key needed",
        )
    elif profile.status != "ok" or not profile.latest_10k:
        st.warning(profile.status_message, title="Select a US 10-K filer")
    else:
        prior_history = list(st.session_state.messages)
        st.session_state.messages.append(
            {"id": uuid.uuid4().hex, "role": "user", "content": prompt}
        )
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            thinking = st.status(":shimmer[Working on it...]", type="compact")

            def _stream_step(step_label: str, step_detail: str) -> None:
                step_box = thinking.status(step_label, type="step", state="complete")
                step_box.markdown(step_detail)

            try:
                embedder = get_embedder()
                result = run_agent(
                    question=prompt,
                    model_id=st.session_state.model_id,
                    api_key=st.session_state.api_key,
                    directory=directory,
                    index=personal_index,
                    embedder=embedder,
                    default_company=active,
                    chat_history=prior_history,
                    on_step=_stream_step,
                )
                n_steps = len(result.steps)
                thinking.update(
                    label=f"{n_steps} step{'s' if n_steps != 1 else ''} taken · {result.elapsed_seconds:.1f}s",
                    state="complete",
                )
                answer = result.answer
                citations = result.citations
                steps = result.steps
                elapsed = result.elapsed_seconds
            except Exception as exc:
                thinking.update(label="Agent error", state="error")
                answer = format_provider_error(exc)
                citations = []
                steps = []
                elapsed = None

            st.markdown(answer)
            render_citations(citations)

        st.session_state.messages.append(
            {
                "id": uuid.uuid4().hex,
                "role": "assistant",
                "content": answer,
                "citations": citations,
                "steps": steps,
                "elapsed": elapsed,
            }
        )
        st.rerun()
