import streamlit as st

from ui.ask import render_ask_view
from ui.figures import render_figures_view
from ui.index_view import render_index_view
from ui.settings import render_settings_view
from ui.sidebar import render_sidebar
from ui.state import init_session_state

st.set_page_config(
    page_title="Filings copilot",
    page_icon=":material/analytics:",
    layout="wide",
)

init_session_state()
render_sidebar()

view = st.session_state.view
if view == "Key figures":
    render_figures_view()
elif view == "My index":
    render_index_view()
elif view == "Settings":
    render_settings_view()
else:
    render_ask_view()
