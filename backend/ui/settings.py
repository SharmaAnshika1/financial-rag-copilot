import streamlit as st

from app.services.llm import SUGGESTED_MODELS, test_tool_calling


def _clear_api_key() -> None:
    st.session_state.api_key = ""


def render_settings_view() -> None:
    """Render AI provider settings (API key, model picker, connection test)."""
    st.title("Settings")
    st.caption("Choose your AI model and enter your own API key. Both stay strictly in this browser session.")

    pending_prompt = st.session_state.get("pending_prompt")
    if pending_prompt:
        with st.container(border=True):
            st.info(
                f"Your question is saved and waiting: **\"{pending_prompt}\"**\n\n"
                "Enter your API key below, then click **Back to Ask & run question**.",
                icon=":material/bookmark:",
            )
            if st.session_state.get("api_key", "").strip():
                col_run, col_dismiss = st.columns([2, 1])
                with col_run:
                    if st.button(
                        "Back to Ask & run question",
                        type="primary",
                        icon=":material/send:",
                        width="stretch",
                    ):
                        st.session_state.run_pending_prompt = True
                        st.session_state.view = "Ask"
                        st.rerun()
                with col_dismiss:
                    if st.button("Discard question", width="stretch"):
                        st.session_state.pending_prompt = None
                        st.rerun()

    with st.container(border=True):
        st.subheader("AI provider")

        st.selectbox(
            "Model",
            options=SUGGESTED_MODELS,
            accept_new_options=True,
            key="model_id",
            persist_state="session",
            help="Pick a tested model or type any 'provider/model' ID (e.g. openai/gpt-6-luna).",
        )

        st.text_input(
            "API key",
            type="password",
            placeholder="Paste your OpenAI, Anthropic, or Gemini key",
            key="api_key",
            persist_state="session",
            help="Used only in your current browser tab. Never written to disk or included in downloaded index files.",
        )

        col_test, col_clear = st.columns([2, 1])
        with col_test:
            if st.button(
                "Test connection",
                icon=":material/bolt:",
                type="primary",
                width="stretch",
            ):
                with st.spinner("Sending a tiny tool-calling test request..."):
                    ok, msg = test_tool_calling(
                        st.session_state.get("model_id", ""),
                        st.session_state.get("api_key", ""),
                    )
                if ok:
                    st.success(msg)
                else:
                    st.error(msg)

        with col_clear:
            st.button(
                "Clear key",
                icon=":material/delete:",
                width="stretch",
                disabled=not bool(st.session_state.get("api_key", "").strip()),
                on_click=_clear_api_key,
            )

    with st.container(border=True):
        st.subheader("Privacy & how your key works")
        st.markdown(
            "- **Session only:** Your API key lives in memory for this browser tab only. Closing or refreshing the tab erases it.\n"
            "- **Never in exports:** Downloaded `.json.gz` index files contain only SEC filing chunks and vectors — never your API key or chat history.\n"
            "- **No key needed for numbers:** You can search any US company and browse SEC XBRL **Key figures** without entering a key."
        )
