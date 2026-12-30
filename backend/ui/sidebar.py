import streamlit as st

from app.services.personal_index import PersonalIndex
from ui.state import create_new_chat, get_active_chat, switch_chat


def render_sidebar() -> None:
    """Render clean workspace navigation, multi-chat history, and session status."""
    personal_index: PersonalIndex = st.session_state.personal_index
    current_view: str = st.session_state.view
    active_chat = get_active_chat()
    has_key = bool(st.session_state.get("api_key", "").strip())

    with st.sidebar:
        st.markdown("### Filings copilot")
        st.caption("SEC filings · verified figures & text")

        if st.button(
            "New chat",
            icon=":material/edit_square:",
            type="primary",
            width="stretch",
        ):
            create_new_chat()
            st.rerun()

        st.space("small")
        st.caption("WORKSPACE")

        nav_items = [
            ("Ask", "Ask", ":material/chat:"),
            ("Key figures", "Key figures", ":material/analytics:"),
            (
                "My index",
                f"My index ({len(personal_index.filings)})" if personal_index.filings else "My index",
                ":material/library_books:",
            ),
            (
                "Settings",
                "Settings" if has_key else "Settings · Add key",
                ":material/tune:",
            ),
        ]

        for view_name, label, icon in nav_items:
            is_active = current_view == view_name
            if st.button(
                label,
                icon=icon,
                type="secondary" if is_active else "tertiary",
                width="stretch",
                key=f"nav_{view_name}",
            ):
                st.session_state.view = view_name
                st.rerun()

        st.divider()
        st.caption("CHATS IN THIS SESSION")

        for chat in st.session_state.chats:
            is_selected = current_view == "Ask" and chat["id"] == active_chat["id"]
            ticker = chat["company"]["ticker"]
            title = chat["title"]
            turn_count = sum(1 for m in chat["messages"] if m["role"] == "user")
            btn_text = f"{ticker} · {title}" if turn_count > 0 else f"New chat ({ticker})"
            if st.button(
                btn_text,
                icon=":material/chat_bubble_outline:",
                type="secondary" if is_selected else "tertiary",
                width="stretch",
                key=f"chat_select_{chat['id']}",
            ):
                switch_chat(chat["id"])
                st.rerun()

        st.divider()
        model_id = st.session_state.get("model_id", "")
        key_status = "API key set" if has_key else "No API key"
        st.caption(f"Model: `{model_id}`")
        st.caption(f"{key_status} · {len(personal_index.filings)} filing(s) indexed")
        if personal_index.filings and not personal_index.downloaded:
            st.caption(":material/info: Index not downloaded yet — a page refresh clears it.")
        st.caption("Session only. Nothing is stored on a server.")
