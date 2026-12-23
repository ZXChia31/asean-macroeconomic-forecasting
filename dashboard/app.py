"""Streamlit dashboard for the published forecasting results. It never runs or trains a model."""
import logging
from pathlib import Path
import streamlit as st
from research_ui.data import ResearchData,TARGETS,TNAMES
from research_ui import views, layout
from research_ui.session_evidence import session_evidence
TITLE='ASEAN-10 Explainable Macroeconomic Forecasting'
st.set_page_config(page_title=TITLE,layout='wide',initial_sidebar_state='expanded')
st.markdown('<style>'+Path(__file__).with_name('research_ui').joinpath('theme.css').read_text(encoding='utf-8')+'</style>',unsafe_allow_html=True)
try:
    d=session_evidence(st.session_state)
except Exception as exc:
    st.error('Evidence verification failed. No results are displayed.')
    logging.exception('Evidence initialisation failed')
    st.stop()
PAGES={'overview':views.overview,'forecast':views.forecast_view,'performance':views.performance_view,'temporal':views.temporal_view,'imf':views.imf_view,'explain':views.explain_view,'methodology':views.methodology}
page=layout.sidebar(d)
layout.page_heading(page)
target=layout.target_selector(TARGETS,TNAMES) if page!='methodology' else st.session_state.get('_context_target',TARGETS[0])
try:
    PAGES[page](d,target)
except Exception as exc:
    st.error('This view could not be verified or displayed. No substituted results are shown.')
    logging.exception('Research view failed')
