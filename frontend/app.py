import httpx
import streamlit as st
BACKEND_URL = "http://127.0.0.1:8000"
st.set_page_config(
    page_title="Financial RAG Copilot",
    page_icon="📊",
    layout="wide",
)
st.title("📊 Financial RAG Copilot")
st.caption("SEC 10-K / 10-Q Document Analysis Assistant")

try:
    response = httpx.get(f"{BACKEND_URL}/health", timeout=5.0)
    response.raise_for_status()
    data = response.json()
    st.success(f"Backend connected: **{data['status']}** (`{data['service']}`)")
except httpx.RequestError as exc:
    st.error(f"Could not reach FastAPI backend at {BACKEND_URL}: {exc}")
except httpx.HTTPStatusError as exc:
    st.error(f"Backend returned an error: HTTP {exc.response.status_code}")
