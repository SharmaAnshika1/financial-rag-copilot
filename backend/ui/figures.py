import pandas as pd
import streamlit as st

from app.services.financials import (
    format_currency,
    format_margin_delta,
    format_percent,
    format_yoy_change,
)
from app.services.personal_index import PersonalIndex, index_company_filing
from app.services.sec import CompanyProfile, search_companies
from ui.state import (
    get_active_chat,
    get_company_financials,
    get_company_profile,
    get_embedder,
    get_sec_directory,
    set_active_company,
)


def _render_financial_panels(profile: CompanyProfile) -> None:
    """Render structured SEC XBRL KPI cards, 3-year bar chart, and annual summary table."""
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

    st.caption(f"Latest fiscal year: **FY{latest.fiscal_year}** (ended `{latest.period_end}`)")
    with st.grid(3, min_column_width=185):
        st.metric(
            label=f"Revenue (FY{latest.fiscal_year})",
            value=format_currency(latest.revenue),
            delta=format_yoy_change(latest.revenue, prev.revenue if prev else None),
            border=True,
            height="stretch",
        )
        st.metric(
            label="Gross margin",
            value=format_percent(latest.gross_margin),
            delta=format_margin_delta(latest.gross_margin, prev.gross_margin if prev else None),
            border=True,
            height="stretch",
        )
        st.metric(
            label="Net income",
            value=format_currency(latest.net_income),
            delta=format_yoy_change(latest.net_income, prev.net_income if prev else None),
            border=True,
            height="stretch",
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
        st.space("small")
        rev_df = pd.DataFrame(rev_rows)
        first_fy, last_fy = rev_rows[0]["period"], rev_rows[-1]["period"]
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis", "valueFormatter": "$%.2fB"},
                "grid": {"left": 150, "right": 75, "top": 12, "bottom": 12},
                "dataset": {"source": rev_df},
                "xAxis": {"type": "value", "show": False},
                "yAxis": {"type": "category"},
                "series": [
                    {
                        "type": "bar",
                        "barWidth": 22,
                        "encode": {"x": "revenue_b", "y": "period"},
                        "label": {"show": True, "position": "right", "formatter": "$%.2fB"},
                    }
                ],
            },
            height=64 + 38 * len(rev_rows),
            alt=f"{profile.name} annual revenue in billions from {first_fy} to {last_fy}",
        )

    # Full annual table directly from SEC XBRL (compact column headers fit cleanly without clipping)
    table_rows = []
    for row in reversed(fin.annual):
        table_rows.append(
            {
                "FY": f"FY{row.fiscal_year}",
                "Ended": row.period_end,
                "Revenue": format_currency(row.revenue),
                "Gross profit": format_currency(row.gross_profit),
                "Margin": format_percent(row.gross_margin),
                "Net income": format_currency(row.net_income),
            }
        )
    st.subheader("Reported annual figures (SEC XBRL)")
    st.dataframe(pd.DataFrame(table_rows), hide_index=True, width="stretch")


def render_figures_view() -> None:
    """Render company search and live SEC XBRL key figures (works without an API key)."""
    st.title("Key figures")
    st.caption("Official annual figures straight from SEC EDGAR XBRL data — no API key needed.")

    directory = get_sec_directory()
    personal_index: PersonalIndex = st.session_state.personal_index

    search_query = st.text_input(
        "Search US company by name or ticker",
        placeholder="e.g. Apple, TSLA, JNJ, JPM, NVDA, SPY, TSM",
        key="figures_search_query",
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
                key="figures_company_picker",
            )
            chosen = matches[chosen_idx]
            set_active_company(chosen.cik, chosen.ticker, chosen.name)

    active = get_active_chat()["company"]
    profile = get_company_profile(active["cik"], active["ticker"], active["name"])

    with st.container(border=True):
        if profile.status == "ok" and profile.latest_10k:
            f10k = profile.latest_10k
            col_info, col_actions = st.columns([3, 2], vertical_alignment="bottom")
            with col_info:
                st.subheader(profile.name)
                st.markdown(
                    f"**{profile.ticker}** · CIK `{profile.cik}` · "
                    f"year ended `{f10k['report_date']}` · "
                    f"[Latest 10-K on SEC.gov]({f10k['url']})"
                )
            with col_actions:
                with st.container(horizontal=True, horizontal_alignment="right"):
                    if st.button(
                        f"Ask about {profile.ticker}",
                        icon=":material/chat:",
                        type="primary",
                    ):
                        st.session_state.view = "Ask"
                        st.rerun()

                    already_indexed = personal_index.has_filing(
                        profile.cik, f10k["accession_number"]
                    )
                    if st.button(
                        "Indexed" if already_indexed else f"Index {profile.ticker} 10-K",
                        icon=":material/check_circle:" if already_indexed else ":material/library_add:",
                        disabled=already_indexed,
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
                                f"Added {filing.ticker} 10-K ({filing.chunk_count} chunks) to My index."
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

            _render_financial_panels(profile)
        else:
            st.subheader(f"{profile.name} ({profile.ticker})")
            st.warning(profile.status_message, title="Not a US 10-K filer")

    st.caption("Information from SEC filings. Not investment advice.")
