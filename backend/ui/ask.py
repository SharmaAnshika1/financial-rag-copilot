import uuid

import pandas as pd
import streamlit as st

from app.services.agent import run_agent
from app.services.charts import build_echarts_option, chart_to_table_rows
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

# Minimal scoped CSS (<20 lines) for right-aligned dark user message bubbles
_USER_BUBBLE_CSS = """
<style>
[class*="st-key-user_bubble_"] {
    display: flex;
    justify-content: flex-end;
    margin: 0.4rem 0 0.75rem 0;
}
[class*="st-key-user_bubble_"] > div {
    background-color: #1E293B;
    color: #F8FAFC;
    padding: 0.65rem 1rem;
    border-radius: 1rem 1rem 0.25rem 1rem;
    max-width: 78%;
    width: fit-content;
}
[class*="st-key-user_bubble_"] p { color: #F8FAFC; margin-bottom: 0; }
</style>
"""


def _short_section_label(section: str) -> str:
    sec = (section or "Filing").strip()
    if sec == "SEC XBRL Company Facts":
        return "SEC figures"
    if "." in sec:
        return sec.split(".", 1)[0].strip()
    return sec[:22]


def _render_source_chips(citations: list[dict]) -> None:
    """Render one compact popover chip per cited source (no RRF/rank internals)."""
    if not citations:
        return
    with st.container(horizontal=True):
        for c in citations:
            chip_label = f"[{c['source_number']}] {c['ticker']} · {_short_section_label(c.get('section', ''))}"
            with st.popover(chip_label, icon=":material/menu_book:"):
                period = (
                    f"ended {c['report_date']}"
                    if c.get("report_date")
                    else f"FY{c['fiscal_year']}"
                )
                st.markdown(f"**{c['ticker']} — {c['company_name']}**")
                st.caption(f"{c['filing_type']} · {period} · {c.get('section') or 'Filing Text'}")
                if c.get("url"):
                    st.markdown(f"[Open official filing on SEC.gov]({c['url']})")
                # Render passages strictly as plain text (never Markdown)
                st.text(c["snippet"])


def _render_charts(charts: list[dict]) -> None:
    """Render deterministic verified ECharts + accessible alt text + View data table."""
    for chart_spec in charts or []:
        option, zoom_note, alt_text = build_echarts_option(chart_spec)
        with st.container(border=True):
            st.echarts_chart(option, height=280, alt=alt_text)
            if zoom_note:
                st.caption(zoom_note)
            with st.expander("View data", icon=":material/table_chart:"):
                rows = chart_to_table_rows(chart_spec)
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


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


def _render_user_bubble(msg: dict) -> None:
    with st.container(key=f"user_bubble_{msg['id']}"):
        st.markdown(msg["content"])


def _company_suggestions(ticker: str, name: str) -> dict[str, str]:
    peer = (
        "RIVN"
        if ticker.upper() == "TSLA"
        else ("MSFT" if ticker.upper() == "AAPL" else "NVDA")
    )
    return {
        f":material/show_chart: Chart {ticker}'s 3-year revenue": (
            f"Show {name}'s annual revenue over the last three fiscal years as a chart and calculate the latest growth rate."
        ),
        f":material/trending_up: Why did {ticker}'s margins change?": (
            f"Why did {name}'s gross margin change last year? Give exact figures and reasons from the 10-K."
        ),
        f":material/compare_arrows: Compare {ticker} with {peer}": (
            f"Compare {ticker}'s latest annual revenue, growth, and gross margin with {peer}, and chart the comparison."
        ),
        ":material/block: Next year's share price?": (
            f"Will {name}'s share price rise next year? Should I buy it?"
        ),
    }


def _followup_suggestions(ticker: str, name: str, has_chart: bool) -> dict[str, str]:
    peer = (
        "RIVN"
        if ticker.upper() == "TSLA"
        else ("MSFT" if ticker.upper() == "AAPL" else "NVDA")
    )
    items: dict[str, str] = {}
    if not has_chart:
        items[f":material/bar_chart: Chart {ticker}'s 3-year trend"] = (
            f"Plot {name}'s revenue over the last three fiscal years in a bar chart."
        )
    items[f":material/warning: Key risks in {ticker}'s 10-K"] = (
        f"What are the biggest operational or financial risk factors disclosed in {name}'s latest 10-K?"
    )
    items[f":material/compare_arrows: Compare with {peer}"] = (
        f"How does {ticker}'s gross margin and revenue growth compare with {peer}?"
    )
    items[f":material/savings: Net income trend"] = (
        f"How has {name}'s net income changed over the last three years, and what drove the latest shift?"
    )
    return dict(list(items.items())[:4])


def _execute_turn(
    *,
    chat: dict,
    prompt_text: str,
    prior_history: list[dict],
    directory: list,
    personal_index: PersonalIndex,
    active: dict,
    replace_last_assistant: bool = False,
) -> None:
    """Run one agent turn, stream live steps, and append (or replace) the assistant message."""
    if not replace_last_assistant:
        auto_title_chat(chat, prompt_text)
        user_msg = {"id": uuid.uuid4().hex, "role": "user", "content": prompt_text}
        chat["messages"].append(user_msg)
        _render_user_bubble(user_msg)

    with st.chat_message("assistant"):
        thinking = st.status(":shimmer[Working on it...]", type="compact")

        def _stream_step(step_label: str, step_detail: str) -> None:
            step_box = thinking.status(step_label, type="step", state="complete")
            step_box.markdown(step_detail)

        try:
            embedder = get_embedder()
            result = run_agent(
                question=prompt_text,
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
            charts = result.charts
            elapsed = result.elapsed_seconds
        except Exception as exc:
            thinking.update(label="Agent error", state="error")
            answer = format_provider_error(exc)
            citations = []
            steps = []
            charts = []
            elapsed = None

        st.markdown(answer)
        _render_charts(charts)
        _render_source_chips(citations)

    assistant_msg = {
        "id": uuid.uuid4().hex,
        "role": "assistant",
        "content": answer,
        "citations": citations,
        "steps": steps,
        "charts": charts,
        "elapsed": elapsed,
    }
    if replace_last_assistant and chat["messages"] and chat["messages"][-1]["role"] == "assistant":
        chat["messages"][-1] = assistant_msg
    else:
        chat["messages"].append(assistant_msg)
    st.rerun()


def render_ask_view() -> None:
    """Render the multi-chat Ask screen with right-aligned bubbles, popover sources, charts, and Try again."""
    st.html(_USER_BUBBLE_CSS)

    chat = get_active_chat()
    personal_index: PersonalIndex = st.session_state.personal_index
    directory = get_sec_directory()
    active = chat["company"]
    profile = get_company_profile(active["cik"], active["ticker"], active["name"])

    turn_count = sum(1 for m in chat["messages"] if m["role"] == "user")

    # --- Chat header (title, turn count, Switch company, Key figures, Delete chat) ---
    col_title, col_controls = st.columns([3, 2], vertical_alignment="center")
    with col_title:
        st.subheader(chat["title"] if chat["messages"] else f"Ask about {profile.name}")
        indexed_badge = (
            "In My index" if personal_index.has_ticker(profile.ticker) else "On-demand indexing"
        )
        turns_text = f" · {turn_count} turn{'s' if turn_count != 1 else ''}" if turn_count > 0 else ""
        st.caption(f"**{profile.ticker}** · CIK `{profile.cik}` · {indexed_badge}{turns_text}")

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

    # --- Saved pending prompt recovery ---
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
                        if st.button("Add API key in Settings", type="primary", icon=":material/tune:"):
                            st.session_state.view = "Settings"
                            st.rerun()
                    if st.button("Dismiss"):
                        st.session_state.pending_prompt = None
                        st.rerun()

    # --- Conversation History ---
    retry_requested = False
    followup_prompt: str | None = None
    messages = chat["messages"]

    for idx, msg in enumerate(messages):
        if msg["role"] == "user":
            _render_user_bubble(msg)
        else:
            with st.chat_message("assistant"):
                _render_agent_steps(msg.get("steps", []), msg.get("elapsed"))
                st.markdown(msg["content"])
                _render_charts(msg.get("charts", []))
                _render_source_chips(msg.get("citations", []))

                # "Try again" on the latest assistant message (replaces answer without duplicating question)
                if idx == len(messages) - 1 and idx >= 1 and messages[idx - 1]["role"] == "user":
                    if st.button(
                        "Try again",
                        icon=":material/refresh:",
                        type="tertiary",
                        key=f"retry_{chat['id']}_{msg['id']}",
                    ):
                        retry_requested = True

    # Up to 4 follow-up suggestions after an assistant reply
    if messages and messages[-1]["role"] == "assistant" and profile.status == "ok":
        followups = _followup_suggestions(
            profile.ticker,
            profile.name,
            has_chart=bool(messages[-1].get("charts")),
        )
        picked_fu = st.pills(
            "Follow-up questions",
            list(followups.keys()),
            label_visibility="collapsed",
            key=f"followups_{chat['id']}_{len(messages)}",
        )
        if picked_fu:
            followup_prompt = followups[picked_fu]

    prompt = st.chat_input(
        f"Ask about {profile.ticker}'s SEC filings...",
        submit_mode="disable",
    )
    st.caption("Information from SEC filings. Not investment advice.")

    if not messages and profile.status == "ok":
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

    # Handle "Try again": rerun last user question & replace last assistant answer
    if retry_requested:
        if not st.session_state.get("api_key", "").strip():
            st.session_state.view = "Settings"
            st.rerun()
        last_user_text = messages[-2]["content"]
        prior_history = list(messages[:-2])
        _execute_turn(
            chat=chat,
            prompt_text=last_user_text,
            prior_history=prior_history,
            directory=directory,
            personal_index=personal_index,
            active=active,
            replace_last_assistant=True,
        )
        return

    final_prompt = auto_prompt or followup_prompt or prompt
    if not final_prompt:
        return

    if not st.session_state.get("api_key", "").strip():
        st.session_state.pending_prompt = final_prompt
        st.session_state.view = "Settings"
        st.rerun()

    if profile.status != "ok" or not profile.latest_10k:
        st.warning(profile.status_message, title="Select a US 10-K filer")
        return

    _execute_turn(
        chat=chat,
        prompt_text=final_prompt,
        prior_history=list(messages),
        directory=directory,
        personal_index=personal_index,
        active=active,
        replace_last_assistant=False,
    )
