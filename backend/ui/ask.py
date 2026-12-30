import uuid

import streamlit as st

from app.services.agent import run_agent
from app.services.llm import format_provider_error
from app.services.personal_index import PersonalIndex
from app.services.sec import search_companies
from ui.state import (
    auto_title_chat,
    delete_chat,
    get_active_chat,
    get_company_profile,
    get_embedder,
    get_sec_directory,
    set_active_company,
)


def _render_citations(citations: list[dict]) -> None:
    if not citations:
        return
    with st.expander(f"Sources ({len(citations)})", icon=":material/menu_book:"):
        for c in citations:
            with st.container(border=True):
                sec_link = f" · [Open on SEC.gov]({c['url']})" if c.get("url") else ""
                period = (
                    f"ended {c['report_date']}"
                    if c.get("report_date")
                    else f"FY{c['fiscal_year']}"
                )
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
                # Plain text (never Markdown) to prevent link/HTML injection from filing text
                st.text(c["snippet"])


def _render_agent_steps(steps: list[dict], elapsed: float | None = None) -> None:
    if not steps:
        return
    n = len(steps)
    sec_note = f" · {elapsed:.1f}s" if elapsed is not None else ""
    label = f"{n} step{'s' if n != 1 else ''} taken{sec_note}"
    with st.status(label, type="compact", state="complete"):
        for step in steps:
            with st.status(step["label"], type="step", state="complete"):
                st.markdown(step["detail"])


def _company_suggestions(ticker: str, name: str) -> dict[str, str]:
    peer = (
        "RIVN"
        if ticker.upper() == "TSLA"
        else ("MSFT" if ticker.upper() == "AAPL" else "NVDA")
    )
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


def render_ask_view() -> None:
    """Render the multi-chat Ask workspace view."""
    chat = get_active_chat()
    personal_index: PersonalIndex = st.session_state.personal_index
    directory = get_sec_directory()
    active = chat["company"]
    profile = get_company_profile(active["cik"], active["ticker"], active["name"])

    # --- Compact workspace header bar ---
    col_title, col_controls = st.columns([3, 2], vertical_alignment="center")
    with col_title:
        st.subheader(chat["title"] if chat["messages"] else f"Ask about {profile.name}")
        indexed_badge = (
            "In My index" if personal_index.has_ticker(profile.ticker) else "On-demand indexing"
        )
        st.caption(f"**{profile.ticker}** · CIK `{profile.cik}` · {indexed_badge}")

    with col_controls:
        with st.container(horizontal=True, horizontal_alignment="right"):
            with st.popover("Switch company", icon=":material/search:"):
                q = st.text_input(
                    "Company name or ticker",
                    placeholder="e.g. AAPL, TSLA, JNJ, NVDA",
                    key=f"ask_switch_q_{chat['id']}",
                )
                if q.strip():
                    matches = search_companies(q, directory, limit=8)
                    if not matches:
                        st.caption("No matching SEC issuer.")
                    else:
                        for m in matches:
                            if st.button(
                                f"{m.ticker} — {m.name}",
                                key=f"pick_{chat['id']}_{m.cik}",
                                width="stretch",
                            ):
                                set_active_company(m.cik, m.ticker, m.name)
                                st.rerun()

            if st.button("Key figures", icon=":material/analytics:"):
                st.session_state.view = "Key figures"
                st.rerun()

            if len(st.session_state.chats) > 1 or chat["messages"]:
                if st.button("Delete chat", icon=":material/delete:", help="Delete this chat"):
                    delete_chat(chat["id"])
                    st.rerun()

    if profile.status != "ok":
        st.warning(profile.status_message, title="Not a US 10-K filer")

    # --- Saved pending prompt recovery (never lose a user's question) ---
    auto_prompt: str | None = None
    pending_prompt = st.session_state.get("pending_prompt")
    has_key = bool(st.session_state.get("api_key", "").strip())

    if pending_prompt:
        if st.session_state.get("run_pending_prompt") and has_key:
            auto_prompt = pending_prompt
            st.session_state.pending_prompt = None
            st.session_state.run_pending_prompt = False
        else:
            with st.container(border=True):
                st.info(f"Saved question: **\"{pending_prompt}\"**", icon=":material/bookmark:")
                with st.container(horizontal=True):
                    if has_key:
                        if st.button("Send now", type="primary", icon=":material/send:"):
                            auto_prompt = pending_prompt
                            st.session_state.pending_prompt = None
                    else:
                        if st.button(
                            "Add API key in Settings",
                            type="primary",
                            icon=":material/tune:",
                        ):
                            st.session_state.view = "Settings"
                            st.rerun()
                    if st.button("Dismiss"):
                        st.session_state.pending_prompt = None
                        st.rerun()

    # --- Conversation History ---
    for msg in chat["messages"]:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant":
                _render_agent_steps(msg.get("steps", []), msg.get("elapsed"))
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                _render_citations(msg.get("citations", []))

    prompt = st.chat_input(
        f"Ask about {profile.ticker}'s SEC filings...",
        submit_mode="disable",
    )
    st.caption("Information from SEC filings. Not investment advice.")

    if not chat["messages"] and profile.status == "ok":
        suggestions = _company_suggestions(profile.ticker, profile.name)
        suggestions_slot = st.empty()
        picked = suggestions_slot.pills(
            "Suggested questions",
            list(suggestions.keys()),
            label_visibility="collapsed",
            key=f"suggestions_{chat['id']}_{profile.ticker}",
        )
        if picked:
            prompt = suggestions[picked]
        if prompt or auto_prompt:
            suggestions_slot.empty()

    final_prompt = auto_prompt or prompt
    if not final_prompt:
        return

    if not st.session_state.get("api_key", "").strip():
        st.session_state.pending_prompt = final_prompt
        st.session_state.view = "Settings"
        st.rerun()

    if profile.status != "ok" or not profile.latest_10k:
        st.warning(profile.status_message, title="Select a US 10-K filer")
        return

    prior_history = list(chat["messages"])
    auto_title_chat(chat, final_prompt)
    chat["messages"].append(
        {"id": uuid.uuid4().hex, "role": "user", "content": final_prompt}
    )

    with st.chat_message("user"):
        st.markdown(final_prompt)

    with st.chat_message("assistant"):
        thinking = st.status(":shimmer[Working on it...]", type="compact")

        def _stream_step(step_label: str, step_detail: str) -> None:
            step_box = thinking.status(step_label, type="step", state="complete")
            step_box.markdown(step_detail)

        try:
            embedder = get_embedder()
            result = run_agent(
                question=final_prompt,
                model_id=st.session_state.get("model_id", ""),
                api_key=st.session_state.get("api_key", ""),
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
        _render_citations(citations)

    chat["messages"].append(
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
