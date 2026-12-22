import uuid
import httpx
import streamlit as st
BACKEND_URL = "http://127.0.0.1:8000"
SUGGESTIONS = {
    ":material/trending_up: NVIDIA data center & risks": "What are NVIDIA's main revenue drivers and key supply chain risks in its FY2026 10-K?",
    ":material/smartphone: Apple products & services": "Summarize Apple's main business segments, products, and regulatory risks from its FY2026 10-K.",
    ":material/cloud: Microsoft AI & cloud strategy": "What does Microsoft report about its cloud and AI investments and risks in its FY2026 10-K?",
    ":material/compare_arrows: Compare AAPL vs NVDA risks": "Compare the major operational and regulatory risks disclosed by Apple and NVIDIA.",
}
st.set_page_config(
    page_title="Financial RAG copilot",
    layout="wide",
)
@st.cache_data(ttl=60)
def fetch_documents() -> list[dict]:
    resp = httpx.get(f"{BACKEND_URL}/documents", timeout=5.0)
    resp.raise_for_status()
    return resp.json()
def render_citations(citations: list[dict]) -> None:
    if not citations:
        return
    with st.expander(f"Sources ({len(citations)})", icon=":material/menu_book:"):
        for c in citations:
            with st.container(border=True):
                st.markdown(
                    f"**[{c['source_number']}] {c['ticker']} — {c['company_name']}** "
                    f"(`{c['filing_type']} FY{c['fiscal_year']}`)"
                )
                st.caption(
                    f"Section: {c.get('section') or 'General'}  |  "
                    f"RRF score: {c['rrf_score']}  |  "
                    f"Vector rank: {c['vector_rank']}  |  "
                    f"Keyword rank: {c['fts_rank']}"
                )
                st.markdown(c["snippet"])
if "messages" not in st.session_state:
    st.session_state.messages = []
with st.sidebar:
    st.header("Financial RAG copilot")
    st.caption("Hybrid search over live SEC 10-K filings")
    if st.button("New chat", icon=":material/edit_square:", width="stretch"):
        st.session_state.messages = []
        st.rerun()
    st.divider()
    try:
        docs = fetch_documents()
        tickers = sorted({d["ticker"] for d in docs})
    except httpx.HTTPError as exc:
        docs = []
        tickers = []
        st.error(f"Could not connect to backend: {exc}", title="Backend offline")
    selected_ticker = st.segmented_control(
        "Company filter",
        options=["All", *tickers],
        default="All",
    )
    top_k = st.slider("Retrieved chunks (top-K)", min_value=1, max_value=8, value=4)
    if docs:
        st.divider()
        st.caption(f"Indexed filings ({len(docs)})")
        for d in docs:
            st.markdown(
                f"- **{d['ticker']}** `{d['filing_type']} FY{d['fiscal_year']}` — {d['company_name']}"
            )
st.title("Financial RAG copilot")
st.caption("Ask grounded questions about indexed SEC 10-K filings with inline citations.")
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            render_citations(msg.get("citations", []))
prompt = st.chat_input(
    "Ask about revenue, margins, AI strategy, or risk factors...",
    submit_mode="disable",
)
if not st.session_state.messages:
    suggestions_slot = st.empty()
    picked = suggestions_slot.pills(
        "Suggested questions",
        list(SUGGESTIONS.keys()),
        label_visibility="collapsed",
    )
    if picked:
        prompt = SUGGESTIONS[picked]
    if prompt:
        suggestions_slot.empty()
if prompt:
    st.session_state.messages.append(
        {"id": uuid.uuid4().hex, "role": "user", "content": prompt}
    )
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.status(":shimmer[Searching SEC filings...]", type="compact") as status:
            payload = {
                "question": prompt,
                "ticker": None if (not selected_ticker or selected_ticker == "All") else selected_ticker,
                "top_k": top_k,
            }
            try:
                resp = httpx.post(f"{BACKEND_URL}/chat", json=payload, timeout=60.0)
                resp.raise_for_status()
                data = resp.json()
                answer = data["answer"]
                citations = data["citations"]
                status.update(
                    label=f"Retrieved {len(citations)} SEC chunks via hybrid search",
                    state="complete",
                )
            except httpx.HTTPError as exc:
                status.update(label="Search failed", state="error")
                answer = f"Request failed: {exc}"
                citations = []
        st.markdown(answer)
        render_citations(citations)
    st.session_state.messages.append(
        {
            "id": uuid.uuid4().hex,
            "role": "assistant",
            "content": answer,
            "citations": citations,
        }
    )