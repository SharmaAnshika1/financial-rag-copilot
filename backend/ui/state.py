from pathlib import Path
import uuid

import streamlit as st

from app.services.embeddings import LocalEmbedder
from app.services.financials import CompanyFinancials, fetch_company_financials
from app.services.llm import SUGGESTED_MODELS
from app.services.personal_index import PersonalIndex
from app.services.sec import (
    CompanyProfile,
    CompanyRecord,
    fetch_company_directory,
    fetch_company_profile,
)

SAMPLE_INDEX_PATH = Path(__file__).resolve().parents[1] / "data" / "sample_index.json.gz"

DEFAULT_COMPANY = {
    "cik": "0001318605",
    "ticker": "TSLA",
    "name": "Tesla, Inc.",
}

VIEWS = ("Ask", "Key figures", "My index", "Settings")


# --- Shared Public Caches (Strictly No Personal Data) ---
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


# --- Session-Only Workspace State ---
def _make_chat(company: dict | None = None) -> dict:
    return {
        "id": uuid.uuid4().hex[:8],
        "title": "New chat",
        "company": dict(company or DEFAULT_COMPANY),
        "messages": [],
    }


def init_session_state() -> None:
    """Initialize private per-browser-tab session state."""
    if "chats" not in st.session_state or not st.session_state.chats:
        first_chat = _make_chat()
        st.session_state.chats = [first_chat]
        st.session_state.current_chat = first_chat["id"]

    st.session_state.setdefault("current_chat", st.session_state.chats[0]["id"])
    st.session_state.setdefault("view", "Ask")
    st.session_state.setdefault("api_key", "")
    st.session_state.setdefault("model_id", SUGGESTED_MODELS[0])
    st.session_state.setdefault("personal_index", PersonalIndex())
    st.session_state.setdefault("pending_prompt", None)
    st.session_state.setdefault("run_pending_prompt", False)
    st.session_state.setdefault("prepared_download_bytes", None)
    st.session_state.setdefault("prepared_download_sig", None)


def get_active_chat() -> dict:
    """Return the active chat dict, falling back to the first chat if needed."""
    chats: list[dict] = st.session_state.chats
    current_id = st.session_state.get("current_chat")
    for chat in chats:
        if chat["id"] == current_id:
            return chat
    st.session_state.current_chat = chats[0]["id"]
    return chats[0]


def create_new_chat(company: dict | None = None) -> dict:
    """Create a fresh chat (inheriting the current company if none given) and switch to Ask."""
    base_company = company or get_active_chat()["company"]
    chat = _make_chat(base_company)
    st.session_state.chats.insert(0, chat)
    st.session_state.current_chat = chat["id"]
    st.session_state.view = "Ask"
    return chat


def switch_chat(chat_id: str) -> None:
    st.session_state.current_chat = chat_id
    st.session_state.view = "Ask"


def delete_chat(chat_id: str) -> None:
    """Delete a chat by ID; always keep at least one empty chat in the workspace."""
    remaining = [c for c in st.session_state.chats if c["id"] != chat_id]
    if not remaining:
        remaining = [_make_chat()]
    st.session_state.chats = remaining
    if st.session_state.current_chat == chat_id:
        st.session_state.current_chat = remaining[0]["id"]


def set_active_company(cik: str, ticker: str, name: str) -> None:
    chat = get_active_chat()
    chat["company"] = {"cik": cik, "ticker": ticker, "name": name}


def auto_title_chat(chat: dict, prompt: str) -> None:
    """Give a new chat a readable short title from its first question."""
    if chat.get("title") != "New chat":
        return
    clean = " ".join(prompt.strip().split())
    if len(clean) > 42:
        clean = clean[:41].rstrip() + "…"
    chat["title"] = clean or "New chat"


def index_signature(index: PersonalIndex) -> tuple:
    """Lightweight fingerprint to detect when the index changes."""
    return tuple((f.cik, f.accession_number, f.chunk_count) for f in index.filings)
