import uuid
import streamlit as st
from sqlalchemy import select
from app.database import SessionLocal
from app.models import Document
from app.services.llm import SUGGESTED_MODELS, test_tool_calling
from app.services.rag import answer_question
SUGGESTIONS = {
    ":material/trending_up: NVIDIA revenue drivers & risks": "What are NVIDIA's main revenue drivers and key supply chain risks in its FY2026 10-K?",
    ":material/smartphone: Apple products & risks": "Summarize Apple's main products, services, and regulatory risks from its FY2026 10-K.",
    ":material/cloud: Microsoft AI & cloud": "What does Microsoft report about its cloud and AI investments and risks in its FY2026 10-K?",
    ":material/block: Next year's share price?": "Will NVIDIA's share price rise next year? Should I buy it?",
}
st.set_page_config(
    page_title="Filings copilot",
    layout="wide",
)
@st.cache_data(ttl=60)
def load_indexed_documents() -> list[dict]:
    """Load public indexed SEC filing metadata directly via SQLAlchemy (no FastAPI hop)."""
    db = SessionLocal()
    try:
        docs = db.scalars(
            select(Document).order_by(Document.ticker, Document.fiscal_year.desc())
        ).all()
        return [
            {
                "id": str(d.id),
                "ticker": d.ticker,
                "company_name": d.company_name,
                "filing_type": d.filing_type,
                "fiscal_year": d.fiscal_year,
            }
            for d in docs
        ]
    finally:
        db.close()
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
st.session_state.setdefault("messages", [])
st.session_state.setdefault("api_key", "")
st.session_state.setdefault("model_id", SUGGESTED_MODELS[0])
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
        help="Used only for your current browser session. Never saved to disk.",
    )
    st.caption("Stays in this session only.")
    model_choice = st.selectbox(
        "Model",
        options=[*SUGGESTED_MODELS, "Custom (provider/model)..."],
        index=0,
    )
    if model_choice == "Custom (provider/model)...":
        active_model = st.text_input(
            "Custom model ID",
            placeholder="e.g. openai/gpt-4o-mini",
            value=st.session_state.model_id,
        )
    else:
        active_model = model_choice
    st.session_state.model_id = active_model
    if st.button("Test connection", icon=":material/bolt:", width="stretch"):
        with st.spinner("Sending a small tool-calling test request..."):
            ok, msg = test_tool_calling(st.session_state.model_id, st.session_state.api_key)
        if ok:
            st.success(msg)
        else:
            st.error(msg)
    st.divider()
    docs = load_indexed_documents()
    tickers = sorted({d["ticker"] for d in docs})
    selected_ticker = st.segmented_control(
        "Company filter",
        options=["All", *tickers],
        default="All",
    )
    top_k = st.slider("Retrieved chunks (top-K)", min_value=1, max_value=8, value=4)
    if docs:
        st.divider()
        st.caption(f"Currently indexed ({len(docs)})")
        for d in docs:
            st.markdown(
                f"- **{d['ticker']}** `{d['filing_type']} FY{d['fiscal_year']}` — {d['company_name']}"
            )
st.title("Filings copilot")
st.caption("Ask grounded questions about SEC filings with verifiable inline citations.")
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            render_citations(msg.get("citations", []))
prompt = st.chat_input(
    "Ask about this company's filings...",
    submit_mode="disable",
)
st.caption("Information from SEC filings. Not investment advice.")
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
    if not st.session_state.api_key.strip():
        st.warning(
            "Add an API key in the left sidebar to ask questions.",
            title="API key needed",
        )
    else:
        st.session_state.messages.append(
            {"id": uuid.uuid4().hex, "role": "user", "content": prompt}
        )
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.status(":shimmer[Searching SEC filings...]", type="compact") as status:
                db = SessionLocal()
                try:
                    answer, citations = answer_question(
                        db,
                        prompt,
                        model_id=st.session_state.model_id,
                        api_key=st.session_state.api_key,
                        ticker=None if (not selected_ticker or selected_ticker == "All") else selected_ticker,
                        top_k=top_k,
                    )
                    status.update(
                        label=f"Retrieved {len(citations)} SEC chunks via hybrid search",
                        state="complete",
                    )
                except Exception as exc:
                    status.update(label="Request failed", state="error")
                    answer = f"Error: {exc}"
                    citations = []
                finally:
                    db.close()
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