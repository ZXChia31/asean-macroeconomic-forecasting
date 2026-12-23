"""Presentation and coordinated selection state only; no numerical calculations."""
from contextlib import contextmanager
from html import escape
import streamlit as st
from .data import CONFIGS, LABELS, REP, COUNTRIES, YEARS

# Persistent, non-widget keys survive when a page's widgets are removed.
RESEARCH_TITLE = "Multi-Paradigm Explainable AI Models for Forecasting GDP Growth and Inflation in ASEAN Economies"
PAGES = {
 'overview':('Research Overview','Annual GDP growth and inflation across the historical ASEAN-10 economies.'),
 'forecast':('GDP Growth and Inflation Forecasting','Country-level annual forecasts, 2010–2024.'),
 'performance':('Comparative Forecast Evaluation','Performance against common observed annual outcomes.'),
 'temporal':('Temporal-Representation Sensitivity','The effect of temporal reconstruction on forecasting difficulty and annual performance.'),
 'imf':('Institutional Forecast Benchmarking','Comparison with preceding-year autumn IMF WEO projections on matched annual outcomes.'),
 'explain':('Model Behaviour and Explainability','Architecture-appropriate explanations of forecasting models and historical predictions.'),
 'methodology':('Methodology and Reproducibility','Experimental design, methodological qualifications and evidence provenance.'),
}
NAV = (
 ('',(('overview','Research Overview',':material/home:'),)),
 ('Forecasting and evaluation',(
 ('forecast','GDP Growth and Inflation Forecasting',':material/show_chart:'),
 ('performance','Comparative Forecast Evaluation',':material/bar_chart:'),
 ('temporal','Temporal-Representation Sensitivity',':material/layers:'),
 ('imf','Institutional Forecast Benchmarking',':material/balance:'))),
 ('Explainability',(('explain','Model Behaviour and Explainability',':material/analytics:'),)),
 ('Research documentation',(('methodology','Methodology and Reproducibility',':material/menu_book:'),)),
)

def eligible_representations(model, configs=CONFIGS):
    return tuple(r for m,r in configs if m==model)

def resolve_choice(value, choices):
    choices=list(choices)
    if not choices:raise ValueError('No eligible selections')
    return value if value in choices else choices[0]

def _sync(widget, state):
    st.session_state[state]=st.session_state[widget]

def selection(options,label,key,formatter=str,shared=None):
    opts=list(options)
    if not opts:raise ValueError('No eligible selection: '+label)
    state='_context_'+(shared or key)
    value=resolve_choice(st.session_state.get(state),opts)
    st.session_state[state]=value
    if st.session_state.get(key)!=value:st.session_state[key]=value
    return st.selectbox(label,opts,format_func=formatter,key=key,on_change=_sync,args=(key,state))

def configuration(key,configs=CONFIGS,columns=None):
    models=tuple(dict.fromkeys(m for m,r in configs))
    a,b=columns if columns is not None else st.columns([1.15,1])
    with a:
        m=selection(models,'Forecasting model',key+'_model',LABELS.get,shared='model')
    with b:
        r=selection(eligible_representations(m,configs),'Temporal representation',key+'_rep',REP.get,shared='rep')
    return m,r

def navigate(page,local=False):
    if page not in PAGES:raise ValueError('Unknown page')
    st.session_state['_page']=page
    if local:st.session_state['_context_xai_scope']='Individual forecast'

def navigate_configuration(page,model,representation,country=None):
    st.session_state['_context_model']=model
    st.session_state['_context_rep']=representation
    if country is not None:st.session_state['_context_country']=country
    navigate(page)

def link(label,page,key,local=False):
    st.button(label,key=key,on_click=navigate,args=(page,local),width="stretch")

def sidebar(d):
    active=st.session_state.setdefault('_page','overview')
    with st.sidebar:
        st.markdown('<div class="research-brand"><div class="brand-name">ASEAN-10</div><div class="brand-subtitle">Explainable Macroeconomic Forecasting</div></div>',unsafe_allow_html=True)
        with st.container(key="research_navigation", border=False, gap=None):
            for index, (group, items) in enumerate(NAV):
                with st.container(
                    key=f"research_nav_group_{index}",
                    border=False,
                    gap=None,
                ):
                    if group:
                        st.markdown(
                            '<div class="nav-group">'
                            + escape(group)
                            + '</div>',
                            unsafe_allow_html=True,
                        )

                    with st.container(
                        key=f"research_nav_items_{index}",
                        border=False,
                        gap=None,
                    ):
                        for slug, label, icon in items:
                            st.button(
                                label,
                                key='nav_' + slug,
                                icon=icon,
                                type='primary' if slug == active else 'secondary',
                                on_click=navigate,
                                args=(slug,),
                                width="stretch",
                            )
        st.markdown('<div class="nav-footer"><strong>Historical ASEAN-10</strong><span>Source observations: 1990–2024</span><span>Principal evaluation: 2010–2024</span><span>'+('Archive review' if d.archive else 'Archived research evidence')+'</span></div>',unsafe_allow_html=True)
    return active

def page_heading(page):
    title,description=PAGES[page]
    if page in ('overview','methodology'):
        st.markdown('<div class="formal-title">'+escape(RESEARCH_TITLE)+'</div>',unsafe_allow_html=True)
    st.title(title)
    st.markdown('<p class="page-description">'+escape(description)+'</p>',unsafe_allow_html=True)

def heading(title,caption=None):
    st.markdown('<div class="research-section"><h2>'+escape(title)+'</h2></div>',unsafe_allow_html=True)
    if caption:st.caption(caption)

@contextmanager
def panel(key,title=None,caption=None,kind='surface'):
    # Native Streamlit containers keep real interactive widgets inside the surface.
    with st.container(border=True,key=f'{kind}_{key}'):
        if title:st.subheader(title)
        if caption:st.caption(caption)
        yield

def target_selector(targets,names):
    state='_context_target'
    key='target_selector'
    value=resolve_choice(st.session_state.get(state),targets)
    st.session_state[state]=value
    if st.session_state.get(key)!=value:st.session_state[key]=value
    return st.radio('Forecast target',targets,format_func=names.get,key=key,horizontal=True,on_change=_sync,args=(key,state))
