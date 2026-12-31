import streamlit as st

from app.services.personal_index import (
    PersonalIndex,
    index_company_filing,
    merge_index,
    serialize_index,
    validate_and_load_index,
)
from app.services.sec import search_companies
from ui.state import (
    SAMPLE_INDEX_PATH,
    get_company_profile,
    get_embedder,
    get_sec_directory,
    index_signature,
)


def _mark_downloaded() -> None:
    st.session_state.personal_index.downloaded = True


def render_index_view() -> None:
    """Render personal session index management, safe .json.gz upload/download, and sample merge."""
    st.title("My index")
    st.caption(
        "Each browser session has its own private filing index. "
        "Download a `.json.gz` file to keep it across page refreshes."
    )

    personal_index: PersonalIndex = st.session_state.personal_index
    directory = get_sec_directory()

    # --- Top action cards: responsive 2-column grid (reflows cleanly on narrower screens) ---
    grid = st.grid(2, min_column_width=290)

    with grid.cell():
        with st.container(border=True, height="stretch"):
            st.subheader("Add a company's 10-K")
            q = st.text_input(
                "Company name or ticker",
                placeholder="e.g. NVDA, MSFT, JNJ, AMZN",
                key="index_search_query",
            )
            if q.strip():
                matches = search_companies(q, directory, limit=8)
                if not matches:
                    st.info(f"No SEC issuer found matching '{q}'.")
                else:
                    labels = [f"{m.ticker} — {m.name} (CIK {m.cik})" for m in matches]
                    idx = st.selectbox(
                        "Choose issuer",
                        options=range(len(matches)),
                        format_func=lambda i: labels[i],
                        key="index_company_picker",
                    )
                    rec = matches[idx]
                    profile = get_company_profile(rec.cik, rec.ticker, rec.name)
                    if profile.status != "ok" or not profile.latest_10k:
                        st.warning(profile.status_message)
                    else:
                        f10k = profile.latest_10k
                        already = personal_index.has_filing(profile.cik, f10k["accession_number"])
                        st.caption(
                            f"Latest 10-K ended `{f10k['report_date']}` · "
                            f"[Open on SEC.gov]({f10k['url']})"
                        )
                        if st.button(
                            "Already indexed" if already else f"Index {profile.ticker} 10-K",
                            icon=":material/check_circle:" if already else ":material/library_add:",
                            type="primary" if not already else "secondary",
                            disabled=already,
                            width="stretch",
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
                                    f"Added {filing.ticker} 10-K ({filing.chunk_count} chunks)."
                                )
                                st.rerun()
                            except Exception as exc:
                                prog.empty()
                                st.error(f"Could not index {profile.ticker}: {exc}")

    with grid.cell():
        with st.container(border=True, height="stretch"):
            st.subheader("Sample & portable files")

            if SAMPLE_INDEX_PATH.exists():
                if st.button(
                    "Add sample index (TSLA, RIVN, AAPL)",
                    icon=":material/auto_awesome:",
                    width="stretch",
                    help="Adds Tesla, Rivian, and Apple without replacing filings you already indexed.",
                ):
                    try:
                        sample_idx = validate_and_load_index(SAMPLE_INDEX_PATH.read_bytes())
                        added = merge_index(personal_index, sample_idx)
                        if added > 0:
                            st.success(f"Added {added} sample filing(s) to your index.")
                            st.rerun()
                        else:
                            st.info("All sample filings (TSLA, RIVN, AAPL) are already in your index.")
                    except ValueError as exc:
                        st.error(str(exc), title="Could not load sample index")

            uploaded = st.file_uploader(
                "Load an index (.json.gz)",
                type=["gz", "json"],
                key="index_view_uploader",
                help="Merges validated filings into your current index without deleting existing ones.",
            )
            if uploaded is not None:
                file_token = f"{uploaded.name}:{uploaded.size}"
                if st.session_state.get("last_loaded_upload") != file_token:
                    try:
                        incoming = validate_and_load_index(uploaded.getvalue())
                        added = merge_index(personal_index, incoming)
                        st.session_state.last_loaded_upload = file_token
                        if added > 0:
                            st.success(f"Added {added} filing(s) from `{uploaded.name}`.")
                        else:
                            st.info(f"All filings in `{uploaded.name}` were already in your index.")
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc), title="Invalid index file")

            # On-demand download generation (never re-zips on unrelated reruns)
            if personal_index.filings:
                st.divider()
                sig = index_signature(personal_index)
                ready = (
                    st.session_state.get("prepared_download_sig") == sig
                    and st.session_state.get("prepared_download_bytes") is not None
                )
                if not ready:
                    if st.button(
                        "Prepare download (.json.gz)",
                        icon=":material/archive:",
                        width="stretch",
                    ):
                        with st.spinner("Compressing your index..."):
                            st.session_state.prepared_download_bytes = serialize_index(
                                personal_index
                            )
                            st.session_state.prepared_download_sig = sig
                        st.rerun()
                else:
                    size_mb = len(st.session_state.prepared_download_bytes) / (1024 * 1024)
                    st.download_button(
                        f"Download my index ({size_mb:.2f} MB)",
                        data=st.session_state.prepared_download_bytes,
                        file_name="filings_copilot_index.json.gz",
                        mime="application/gzip",
                        icon=":material/download:",
                        type="primary",
                        width="stretch",
                        on_click=_mark_downloaded,
                    )

    # --- Indexed filings list ---
    st.space("small")
    with st.container(border=True):
        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
            st.subheader(
                f"Indexed filings ({len(personal_index.filings)} filings · {len(personal_index.chunks)} chunks)"
            )
            if personal_index.filings:
                if st.button("Clear all", icon=":material/delete:"):
                    st.session_state.personal_index = PersonalIndex()
                    st.session_state.prepared_download_bytes = None
                    st.session_state.prepared_download_sig = None
                    st.session_state.pop("last_loaded_upload", None)
                    st.rerun()

        if not personal_index.filings:
            st.info(
                "Your index is empty. Click **Add sample index (TSLA, RIVN, AAPL)** above, "
                "add a company, or simply ask a question in **Ask** — filings are indexed automatically when needed."
            )
        else:
            if personal_index.downloaded:
                st.caption(":material/check_circle: Downloaded — you can load this file back after a refresh.")
            else:
                st.caption(":material/warning: Not downloaded yet — refreshing the page will clear this index.")

            for row_idx, f in enumerate(list(personal_index.filings)):
                with st.container(border=True):
                    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
                        with st.container():
                            st.markdown(
                                f"**{f.ticker} — {f.company_name}** (`{f.form}`, ended `{f.report_date}`)"
                            )
                            st.caption(
                                f"{f.chunk_count} chunks · [Open on SEC.gov]({f.url})"
                            )
                        if st.button(
                            "Remove",
                            key=f"remove_{row_idx}_{f.cik}_{f.accession_number}",
                            icon=":material/close:",
                        ):
                            personal_index.remove_filing(f.cik, f.accession_number)
                            st.rerun()
