import os
import uuid
from pathlib import Path
import httpx
import streamlit as st
from dotenv import load_dotenv
ROOT_ENV_FILE = Path(__file__).resolve().parents[1] / ".env"
load_dotenv(ROOT_ENV_FILE)
BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")
SUPABASE_URL = os.getenv("SUPABASE_URL", "").rstrip("/")
SUPABASE_ANON_KEY = os.getenv("SUPABASE_ANON_KEY", "")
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
def supabase_sign_up(email: str, password: str) -> dict:
    resp = httpx.post(
        f"{SUPABASE_URL}/auth/v1/signup",
        headers={"apikey": SUPABASE_ANON_KEY, "Content-Type": "application/json"},
        json={"email": email, "password": password},
        timeout=15.0,
    )
    data = resp.json()
    if resp.status_code >= 400:
        raise ValueError(data.get("msg") or data.get("error_description") or str(data))
    return data
def supabase_sign_in(email: str, password: str) -> dict:
    resp = httpx.post(
        f"{SUPABASE_URL}/auth/v1/token?grant_type=password",
        headers={"apikey": SUPABASE_ANON_KEY, "Content-Type": "application/json"},
        json={"email": email, "password": password},
        timeout=15.0,
    )
    data = resp.json()
    if resp.status_code >= 400:
        raise ValueError(data.get("error_description") or data.get("msg") or str(data))
    return data
def auth_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {st.session_state.access_token}"}
def sign_out() -> None:
    for key in ("access_token", "user_email", "conversation_id", "messages"):
        st.session_state.pop(key, None)
@st.cache_data(ttl=60)
def fetch_documents() -> list[dict]:
    resp = httpx.get(f"{BACKEND_URL}/documents", timeout=5.0)
    resp.raise_for_status()
    return resp.json()
def fetch_conversations() -> list[dict]:
    resp = httpx.get(f"{BACKEND_URL}/conversations", headers=auth_headers(), timeout=10.0)
    if resp.status_code == 401:
        sign_out()
        st.rerun()
    resp.raise_for_status()
    return resp.json()
def load_conversation(conversation_id: str) -> None:
    resp = httpx.get(
        f"{BACKEND_URL}/conversations/{conversation_id}/messages",
        headers=auth_headers(),
        timeout=10.0,
    )
    resp.raise_for_status()
    st.session_state.conversation_id = conversation_id
    st.session_state.messages = resp.json()
def start_new_chat() -> None:
    st.session_state.conversation_id = None
    st.session_state.messages = []
def delete_active_conversation() -> None:
    conv_id = st.session_state.get("conversation_id")
    if not conv_id:
        return
    resp = httpx.delete(
        f"{BACKEND_URL}/conversations/{conv_id}",
        headers=auth_headers(),
        timeout=10.0,
    )
    resp.raise_for_status()
    start_new_chat()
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
if "access_token" not in st.session_state:
    _, center, _ = st.columns([1, 1.4, 1])
    with center:
        st.title("Financial RAG copilot")
        st.caption("Sign in to query indexed SEC 10-K filings with saved history and citations.")
        if not SUPABASE_URL or not SUPABASE_ANON_KEY:
            st.error("Missing SUPABASE_URL or SUPABASE_ANON_KEY in root .env.", title="Configuration error")
            st.stop()
        tab_login, tab_signup = st.tabs(["Sign in", "Create account"])
        with tab_login:
            with st.form("login_form"):
                email = st.text_input("Email address")
                password = st.text_input("Password", type="password")
                submitted = st.form_submit_button("Sign in", type="primary", width="stretch")
                if submitted:
                    try:
                        session = supabase_sign_in(email.strip(), password)
                        st.session_state.access_token = session["access_token"]
                        st.session_state.user_email = session["user"]["email"]
                        st.session_state.conversation_id = None
                        st.session_state.messages = []
                        st.rerun()
                    except Exception as exc:
                        st.error(str(exc), title="Sign in failed")
        with tab_signup:
            with st.form("signup_form"):
                new_email = st.text_input("Email address", key="signup_email")
                new_password = st.text_input(
                    "Password (min 6 characters)",
                    type="password",
                    key="signup_password",
                )
                created = st.form_submit_button("Create account", type="primary", width="stretch")
                if created:
                    try:
                        data = supabase_sign_up(new_email.strip(), new_password)
                        if data.get("access_token"):
                            st.session_state.access_token = data["access_token"]
                            st.session_state.user_email = data["user"]["email"]
                            st.session_state.conversation_id = None
                            st.session_state.messages = []
                            st.rerun()
                        else:
                            st.success(
                                "Account created! Check your email to confirm, or sign in.",
                                title="Account ready",
                            )
                    except Exception as exc:
                        st.error(str(exc), title="Sign up failed")
    st.stop()
st.session_state.setdefault("conversation_id", None)
st.session_state.setdefault("messages", [])
with st.sidebar:
    st.header("Financial RAG copilot")
    st.caption(f"Signed in as {st.session_state.user_email}")
    with st.container(horizontal=True):
        st.button(
            "New chat",
            icon=":material/edit_square:",
            width="stretch",
            on_click=start_new_chat,
        )
        st.button(
            "",
            icon=":material/logout:",
            help="Sign out",
            on_click=sign_out,
        )
    st.divider()
    st.caption("Recent chats")
    try:
        conversations = fetch_conversations()
    except httpx.HTTPError as exc:
        conversations = []
        st.error(f"Could not load chats: {exc}", title="Backend error")
    if not conversations:
        st.caption("No saved chats yet.")
    else:
        with st.container(gap=None):
            active_id = st.session_state.conversation_id
            for conv in conversations:
                label = conv["title"]
                is_active = conv["id"] == active_id
                st.button(
                    f"**{label}**" if is_active else label,
                    type="tertiary",
                    wrap=False,
                    width="stretch",
                    key=f"conv_{conv['id']}",
                    on_click=load_conversation,
                    args=(conv["id"],),
                )
    if st.session_state.conversation_id:
        st.button(
            "Delete current chat",
            icon=":material/delete:",
            type="tertiary",
            on_click=delete_active_conversation,
        )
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
        key=f"suggestions_{st.session_state.conversation_id or 'new'}",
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
                "conversation_id": st.session_state.conversation_id,
            }
            try:
                resp = httpx.post(
                    f"{BACKEND_URL}/chat",
                    headers=auth_headers(),
                    json=payload,
                    timeout=60.0,
                )
                if resp.status_code == 401:
                    sign_out()
                    st.rerun()
                resp.raise_for_status()
                data = resp.json()
                st.session_state.conversation_id = data["conversation_id"]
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
    st.rerun()