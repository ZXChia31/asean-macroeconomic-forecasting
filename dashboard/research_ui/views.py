"""Research pages. Each view reads its declared, checksum-validated publication."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from .data import *
from . import charts, layout
import logging
from .live import run_live, ReproductionBusy
from core.evidence import RTOL,ATOL

def table(q,key,cols=None,rename=None,details=None):
    q=q if cols is None else q.loc[:,cols]
    headers={
        'feature_id':'Feature','category':'Feature category','n_forecasts':'Forecasts','retained_forecasts':'Retained forecasts',
        'mean_signed_pp':'Mean signed attribution (pp)','mean_absolute_net_pp':'Mean absolute net attribution (pp)',
        'mean_absolute_position_mass_pp':'Mean absolute position mass (pp)','rank_absolute_net':'Attribution rank',
        'net_shap_pp':'Net SHAP (pp)','terminal_shap_pp':'Terminal SHAP (pp)','earlier_valid_shap_pp':'Earlier valid SHAP (pp)',
        'padding_shap_pp':'Padding SHAP (pp)','position_mass_pp':'Position mass (pp)',
        'mean_abs_response_pp':'Mean absolute forecast response (pp)','mean_delta_rmse_pp':'Mean RMSE change (pp)',
        'rank_on_common_support':'Common-support rank','target_year':'Target year','country_code':'Economy code',
        'n_matched':'Matched observations','omitted_year':'Omitted year','remaining_years':'Remaining years',
        'rmse_difference_pp':'RMSE difference (pp)','research_rmse_pp':'Research RMSE (pp)','imf_rmse_pp':'IMF RMSE (pp)',
        'mean_difference':'Mean loss difference (pp²)','potential_forecasts':'Potential forecasts',
        'relative_position_quartile':'Relative position quartile','weight':'Attention mass','uniform_mass':'Uniform reference mass',
        'representation':'Temporal representation','model':'Forecasting model','n':'Observations','n_years':'Years','n_countries':'Economies',
    }
    shown=q.rename(columns={c:(rename or {}).get(c,headers.get(c,c.replace('_',' ').capitalize())) for c in q.columns})
    # CSV preserves exact numbers rather than rounding the underlying evidence.
    def render():
        st.dataframe(shown,hide_index=True,width="stretch")
        st.download_button('Download CSV',lambda:q.to_csv(index=False).encode('utf-8'),file_name=key+'.csv',mime='text/csv',key='csv_'+key,on_click='ignore')
    if details:
        with st.expander(details):render()
    else:render()

def figure(key,factory,*args,**kwargs):
    from .rendering import screen_chart, export_chart
    with layout.panel('figure_'+key):
        st.image(screen_chart(st.session_state,factory,args,kwargs),width="stretch")
        a,b=st.columns(2)
        # Callable downloads render only after an explicit click; capture the exact
        # arguments of the displayed chart, not mutable widget state.
        with a:st.download_button('PNG · 300 dpi',lambda:export_chart(factory,args,kwargs,'png'),file_name=key+'.png',mime='image/png',key='png_'+key,on_click='ignore')
        with b:st.download_button('PDF · vector',lambda:export_chart(factory,args,kwargs,'pdf'),file_name=key+'.pdf',mime='application/pdf',key='pdf_'+key,on_click='ignore')

def picker(options,label,key,formatter=str):
    shared={'fc_country':'country','xai_country':'country','fc_year':'year','xai_year':'year','perf_geo':'geography','xai_geo':'geography'}.get(key)
    return layout.selection(options,label,key,formatter,shared)

def choose_config(key,configurations=CONFIGS):
    return layout.configuration(key,configurations)

def choose_geo(key,options=GEO):
    return picker(options,'Geographical scope',key,geo_name)

def section(title,caption=None):
    layout.heading(title,caption)

def numeric(v,fmt='.3f'):
    return format(float(v),fmt) if pd.notna(v) else 'Unavailable'

METRIC_COLS=['model','representation','n','n_years','n_countries','rmse_pp','mae_pp','mape_pct','r2']
METRIC_NAMES={'model':'Model','representation':'Representation','n':'Scorable forecasts','n_years':'Years','n_countries':'Economies','rmse_pp':'RMSE (pp)','mae_pp':'MAE (pp)','mape_pct':'MAPE (%)','r2':'Weighted R²','rmse_rank':'RMSE rank'}
def overview(d,target):
    q=d.scored
    allm=d.table(PE,'configuration_metrics')
    best=pd.concat([select_metrics(allm,t,'ASEAN-10').head(1) for t in TARGETS])
    # A concise editorial introduction; no marketing language or duplicate title.
    with layout.panel('overview_scope'):
        st.markdown('**Research framework.** Four forecasting paradigms and three temporal representations are evaluated against observed annual GDP growth and inflation. Explainability is applied according to model architecture and historical evidence.')
        a,b,c,e=st.columns(4)
        a.metric('Economies',q.country_code.nunique());b.metric('Evaluation years',q.target_year.nunique())
        c.metric('Annual forecasts',f'{len(q):,}');e.metric('Scorable forecasts',f'{q.scorable.sum():,}')
    section('Principal Forecasting Results','Lowest year-balanced RMSE by target on common observed support.')
    a,b=st.columns(2)
    for col,(_,row) in zip((a,b),best.iterrows()):
        with col:
            with layout.panel('best_'+row.target,TNAMES[row.target]):
                st.metric('Lowest RMSE',numeric(row.rmse_pp)+' pp')
                st.markdown('**'+LABELS[row.model]+'** · '+REP[row.representation])
                st.caption(f'Weighted R²: {row.r2:.3f} | MAE: {row.mae_pp:.3f} pp | n = {row.n}')
    best['target']=best.target.map(TNAMES)
    table(display_configs(best),'overview_best',['target',*METRIC_COLS],{**METRIC_NAMES,'target':'Target'},details='Principal annual evaluation metrics')
    section('Temporal-Representation Sensitivity')
    with layout.panel('overview_temporal'):
        matched=filter_rows(d.table(PE,'paired_comparisons'),target=target,family='primary_li_minus_cf')
        lower=int((matched.mean_difference<0).sum())
        st.write(f'For {TNAMES[target].lower()}, linear interpolation has lower mean squared loss than carry-forward in {lower} of {len(matched)} paired model comparisons. This is descriptive, not a significance test.')
        st.caption('Reconstruction changes temporal dependence without adding observed weekly economic information.')
        layout.link('Examine temporal-representation sensitivity','temporal','overview_temporal_link')
    section('Forecasting Performance by Temporal Representation','Five lowest-RMSE configurations and the two annual-native baselines. Full rankings are available in Comparative Forecast Evaluation.')
    m=select_metrics(allm,target,'ASEAN-10').copy()
    m=m.loc[m.index.isin(m.head(5).index)|m.model.isin(['naive','arima'])].copy()
    m['configuration']=[config_name((a,b)) for a,b in zip(m.model,m.representation)]
    figure('overview_rmse_'+target, charts.ranked, m, 'configuration', 'rmse_pp', 'Year-balanced RMSE (percentage points)', [charts.COLORS[x] for x in m.representation])
    st.caption('Annual-native denotes the univariate baselines. Rankings alone do not establish statistically significant superiority.')
    a,b=st.columns(2)
    with a:layout.link('Compare forecasting performance','performance','overview_perf_link')
    with b:layout.link('Examine model behaviour','explain','overview_explain_link')
    section('Institutional Forecast Benchmarking','Main IMF-matched sample; not the principal annual evaluation sample.')
    b=d.table(IM,'matched_benchmark_metrics')
    b=filter_rows(b,target=target,support='main')
    imf=b.loc[b.model.eq('imf_weo')].iloc[0]
    research=b.loc[~b.model.eq('imf_weo')].sort_values('rmse_pp').iloc[0]
    with layout.panel('overview_imf'):
        a,c,e=st.columns(3)
        a.metric('Lowest research RMSE',numeric(research.rmse_pp)+' pp')
        c.metric('IMF WEO RMSE',numeric(imf.rmse_pp)+' pp')
        e.metric('Matched annual outcomes',int(imf.n))
        st.caption(config_name((research.model,research.representation))+'; historical information sets are not assumed equivalent.')
        layout.link('Examine institutional benchmarking','imf','overview_imf_link')
    with layout.panel('overview_limits','Research Limitations',kind='note'):
        st.write('Reference years are restricted to k − 2 or earlier. The WDI snapshot is not a verified real-time historical vintage. Low reconstruction errors do not establish improved annual forecasting.')
        st.caption(f'All {len(d.reproduction):,} historical forecasts were previously reproduced and verified within the established numerical tolerance.')

def forecast_view(d,target):
    with layout.panel('forecast_filters','Forecast Configuration',kind='filter'):
        a,b,c_col,r_col=st.columns([1,.64,1.2,1.1])
        with a:c=picker(COUNTRIES,'Economy','fc_country',geo_name)
        with b:y=picker(YEARS,'Target year','fc_year')
        m,r=layout.configuration('fc_config',columns=(c_col,r_col))
    q=filter_rows(d.scored,target=target,country_code=c,model=m,representation=r).sort_values('target_year')
    a=q.loc[q.target_year.eq(y)].iloc[0]
    section('Observed and Forecast Annual Outcomes',f'{geo_name(c)} · {TNAMES[target]} · {config_name((m,r))}')
    left,right=st.columns([2.15,1],gap='medium')
    with left:
        figure('annual_series_'+c+'_'+target+'_'+m+'_'+r, charts.forecast, q, selected_year=y)
        st.caption('The gold vertical line marks the selected target year. Missing observed outcomes are not imputed or scored.')
    with right:
        with layout.panel('forecast_year','Country-Level Forecast Results',str(y)):
            st.metric('Observed annual outcome',numeric(a.observed_target)+'%' if a.scorable else 'Unavailable')
            st.metric('Archived annual forecast',numeric(a.prediction)+'%')
            st.metric('Absolute error',numeric(a.absolute_error)+' pp' if a.scorable else 'Not scorable')
            st.caption(f'Nominal forecast origin: {a.nominal_origin_year} | Predictor reference-year cutoff: {a.max_reference_year}.')
            layout.link('Explain this forecast','explain','forecast_explain',local=True)
    prior=filter_rows(d.reproduction,model_id=a.model_id,sample_id=a.sample_id).iloc[0]
    section('Historical Forecast Reproduction')
    with layout.panel('forecast_reproduction',kind='note'):
        st.caption('Stored results from prior verified historical reproduction.')
        a1,a2=st.columns(2)
        a1.metric('Previously reproduced forecast',f'{prior.reproduced_prediction:.6f}%')
        a2.metric('Absolute reproduction difference',f'{prior.absolute_difference_pp:.8g} pp')
        if d.live_reason:
            logging.warning(d.live_reason)
            st.info('Historical reproduction is currently unavailable.')
        else:
            st.caption('Reproduce the selected historical forecast using the original forecasting system and eligible historical inputs. No retraining or future-year forecasting is performed.')
            if st.button('Reproduce forecast',type='primary',key='run_live'):
                with st.spinner('Reproducing the selected historical forecast...'):
                    try:
                        result=run_live(d,a)
                        st.session_state['_live_result']=(str(a.model_id),str(a.sample_id),result)
                    except Exception as exc:
                        st.session_state.pop('_live_result',None)
                        if isinstance(exc, ReproductionBusy):
                            st.info(str(exc))
                        else:
                            logging.exception('Historical reproduction failed')
                            st.error('Historical reproduction failed. No stored result has been substituted.')
            saved=st.session_state.get('_live_result')
            if saved and saved[:2]==(str(a.model_id),str(a.sample_id)):
                result=saved[2]
                st.success(f"Newly reproduced forecast: {result['prediction']:.8f}% | Absolute difference: {result['absolute_difference_pp']:.9g} pp. Verified within numerical tolerance.")
        st.caption('Historical inputs are restricted by reference year. Their availability at the original forecast date has not been independently verified.')
    section('Annual Forecast Results')
    table(q,'forecast_'+c+'_'+target+'_'+m+'_'+r,['target_year','nominal_origin_year','max_reference_year','prediction','observed_target','absolute_error','scorable','exclusion_reason'],
          {'target_year':'Target year','prediction':'Forecast (%)','observed_target':'Observed (%)','absolute_error':'Absolute error (pp)'},details='Forecast evaluation records, 2010–2024')

def performance_view(d,target):
    with layout.panel('performance_filters','Forecast Evaluation Configuration',kind='filter'):
        a,b=st.columns(2)
        with a:geo=choose_geo('perf_geo')
        with b:metric=picker(['rmse_pp','mae_pp','mape_pct','r2'],'Evaluation metric','perf_metric',lambda x:METRIC_NAMES[x])
    q=select_metrics(d.table(PE,'configuration_metrics'),target,geo)
    section('Regional Forecasting Performance' if geo=='ASEAN-10' else 'Country-Level Forecasting Performance' if geo in COUNTRIES else 'Income-Group-Stratified Performance',geo_name(geo))
    q=q.sort_values(metric,ascending=metric!='r2',na_position='last')
    z=q.dropna(subset=[metric]).copy();z['configuration']=[config_name(x) for x in zip(z.model,z.representation)]
    if not z.empty:
        left,right=st.columns([2.2,1],gap='medium')
        with left:figure('performance_'+target+'_'+metric, charts.ranked, z, 'configuration', metric, METRIC_NAMES[metric], [charts.COLORS[x] for x in z.representation])
        with right:
            v=z.iloc[0]
            with layout.panel('performance_best','Leading Configuration'):
                st.markdown('**'+LABELS[v.model]+'** · '+REP[v.representation])
                st.metric(METRIC_NAMES[metric],numeric(v[metric]))
                st.caption(f'{v.n} scorable forecasts · {v.n_years} evaluation years · {v.n_countries} economies')
                if metric!='rmse_pp':st.metric('RMSE (pp)',numeric(v.rmse_pp))
                if metric!='r2':st.metric('Weighted R²',numeric(v.r2))
                st.caption('Descriptive ranking on common observed support.')
                st.button('Examine annual forecasts',key='performance_forecast_link',on_click=layout.navigate_configuration,args=('forecast',v.model,v.representation,geo if geo in COUNTRIES else None),width='stretch')
    table(display_configs(q),'principal_metrics',METRIC_COLS+['rmse_rank','mape_n','mape_zero_excluded'],METRIC_NAMES,details='All principal forecast evaluation metrics')
    st.caption('Common observed support; years receive equal weight and economies receive equal weight within each year. MAPE excludes zero actuals and is sensitive to near-zero rates. Negative R² is possible.')
    section('Paired Annual Loss Comparisons','Regional matched comparisons; negative A − B means lower squared loss for A. No significance claim.')
    pairs=filter_rows(d.table(PE,'paired_comparisons'),target=target)
    families=pairs.family.unique()
    family=picker(families,'Comparison family','pair_family',lambda x:x.replace('_',' ').capitalize())
    p=pairs.loc[pairs.family.eq(family)].copy()
    p['comparison']= [config_name((a,r))+' vs '+config_name((b,s)) for a,r,b,s in zip(p.model_a,p.representation_a,p.model_b,p.representation_b)]
    table(p,'paired_comparisons',['comparison','n_matched','n_years','rmse_a_pp','rmse_b_pp','mean_difference','loo_min','loo_max','loo_sign_reversal','inference'],{'mean_difference':'Mean A − B (pp²)','loo_min':'LOYO minimum (pp²)','loo_max':'LOYO maximum (pp²)'})
    cid=picker(p.comparison_id,'Paired comparison','pair_id',dict(zip(p.comparison_id,p.comparison)).get)
    v=filter_rows(d.table(PE,'paired_annual_losses'),target=target,comparison_id=cid)
    figure('annual_paired_loss', charts.line, v, 'target_year', 'difference', 'Annual squared-loss difference (pp²)', 'Target year', zero=True)
    loo=filter_rows(d.table(PE,'leave_one_year_out'),target=target,comparison_id=cid)
    section('Leave-One-Year-Out Sensitivity')
    table(loo,'leave_one_year_out',['omitted_year','remaining_years','mean_difference'])
    st.caption('Leave-one-year-out assesses descriptive sensitivity to a single evaluation year; it is not a confidence interval or hypothesis test.')

def temporal_view(d,target):
    with layout.panel('temporal_definitions','Temporal Representations of Annual Observations',kind='note'):
        st.markdown('**Annual-engineered:** annual observations with engineered predictors. **Carry-forward:** annual anchors held on a weekly grid. **Linear interpolation:** weekly-grid values interpolated from eligible annual anchors.')
        st.caption('The principal evaluation remains annual for all representations.')
    section('Matched Annual Forecasting Performance','Same observed annual outcomes, matched across carry-forward and linear interpolation.')
    q=filter_rows(d.table(PE,'paired_comparisons'),target=target,family='primary_li_minus_cf')
    q['system']=q.model_a.map(LABELS)
    figure('temporal_annual_'+target, charts.ranked, q, 'system', 'mean_difference', 'LI − CF mean squared loss (pp²)')
    table(q,'temporal_paired',['system','n_matched','n_years','rmse_a_pp','rmse_b_pp','mean_difference','loo_sign_reversal'],{'rmse_a_pp':'LI RMSE (pp)','rmse_b_pp':'CF RMSE (pp)','mean_difference':'LI − CF (pp²)'},details='Complete matched annual loss comparisons')
    section('Synthetic Weekly Persistence Diagnostics','Separate retrospective diagnostic of reconstruction smoothness; not an annual forecasting leaderboard.')
    geo=choose_geo('tempor_geo',('ASEAN-10',*COUNTRIES))
    a=filter_rows(d.table(TD,'annual_anchor_persistence_summary'),target=target,country_code=geo)
    w=filter_rows(d.table(TD,'synthetic_weekly_persistence_summary'),target=target,country_code=geo)
    st.write('Observed annual-anchor transitions')
    table(a,'annual_anchor',['complete_intervals','possible_intervals','rmse_pp','mae_pp'],{'rmse_pp':'RMSE (pp)','mae_pp':'MAE (pp)'})
    st.write('Reconstructed one-week transitions')
    table(display_configs(w),'synthetic_weekly',['representation','complete_intervals','weekly_transitions','rmse_pp','mae_pp','unchanged_proportion'],{'rmse_pp':'RMSE (pp)','mae_pp':'MAE (pp)','unchanged_proportion':'Unchanged proportion'})
    z=w.copy();z['label']=z.representation.map(REP)
    figure('weekly_persistence_'+target, charts.ranked, z, 'label', 'rmse_pp', 'Synthetic one-week persistence RMSE (pp)', [charts.COLORS[x] for x in z.representation])
    st.caption('Different horizons and outcome constructions prevent direct inference from weekly RMSE to annual forecasting accuracy.')
    section('Later-Anchor Dependency Audit','Retrospective synthetic diagnostic only; not the historically eligible predictor construction used in the principal annual forecasts.')
    table(display_configs(filter_rows(d.table(TD,'later_anchor_dependency_summary'),target=target)),'later_anchor_dependency')

def imf_view(d,target):
    with layout.panel('imf_filters','Benchmark Eligibility',kind='filter'):
        support=picker(['main','explicit_calendar_only'],'Regional comparison sample','imf_support',lambda x:'Main matched sample' if x=='main' else 'Explicit-calendar-only sensitivity')
        st.caption('Historical information sets are not assumed equivalent.')
    section('Matched IMF WEO Forecast Comparisons')
    q=filter_rows(d.table(IM,'matched_benchmark_metrics'),target=target,support=support)
    imf=q.loc[q.model.eq('imf_weo')].iloc[0]
    ranked=q.loc[~q.model.eq('imf_weo')].sort_values('rmse_pp')
    a,b,c=st.columns(3);a.metric('IMF RMSE',numeric(imf.rmse_pp)+' pp' if imf.n else 'Unavailable');b.metric('Lowest research RMSE',numeric(ranked.iloc[0].rmse_pp)+' pp' if imf.n else 'Unavailable');c.metric('Matched outcomes',int(imf.n))
    z=q.sort_values('rmse_pp').copy();z['configuration']=[config_name(x) if x[0]!='imf_weo' else 'IMF WEO' for x in zip(z.model,z.representation)]
    if imf.n:
        figure('imf_matched_'+target, charts.ranked, z, 'configuration', 'rmse_pp', 'Matched annual RMSE (pp)', [charts.COLORS[x] for x in z.representation])
    else:
        st.info('No eligible matched observations in this sensitivity sample. No metric or chart is inferred; the main benchmark remains separate.')
    table(display_configs(z),'imf_metrics',METRIC_COLS+['rmse_difference_pp'],METRIC_NAMES,details='All matched institutional evaluation metrics')
    section('Country-Level Benchmarking','Main matched sample only. Not all historical ASEAN-10 economies have eligible WEO comparisons.')
    m,r=choose_config('imf_config')
    country=filter_rows(d.table(IM,'country_benchmark_metrics'),target=target,model=m,representation=r)
    country['Economy']=country.country_code.map(COUNTRY_NAMES)
    table(country,'imf_country',['Economy','n','research_rmse_pp','imf_rmse_pp','rmse_difference_pp'])
    annual=filter_rows(d.table(IM,'annual_paired_losses'),target=target,model=m,representation=r)
    figure('imf_annual_loss', charts.line, annual, 'target_year', 'difference_pp2', 'Research − IMF squared loss (pp²)', 'Target year', zero=True)
    with st.expander('Benchmark inclusion and exclusions'):
        table(filter_rows(d.table(IM,'benchmark_coverage'),target=target),'imf_coverage')

def explain_view(d,target):
    with layout.panel('explain_filters','Explanation Configuration',kind='filter'):
        model,rep=choose_config('xai_config')
        mode=picker(['Geographical and period summaries','Individual forecast'],'Explanation scope','xai_scope')
    if mode=='Geographical and period summaries':
        a,b=st.columns(2)
        with a:geo=choose_geo('xai_geo')
        with b:period=picker(PERIODS,'Historical period','xai_period')
        explain_summary(d,target,model,rep,geo,period)
    else:
        a,b=st.columns(2)
        with a:country=picker(COUNTRIES,'Economy','xai_country',geo_name)
        with b:year=picker(YEARS,'Target year','xai_year')
        row=filter_rows(d.scored,target=target,model=model,representation=rep,country_code=country,target_year=year).iloc[0]
        st.metric('Archived annual forecast',numeric(row.prediction)+'%')
        explain_local(d,row)
    if model=='xgboost' and rep in ('annual','carry_forward'):
        with st.expander('Selective Partial Dependence Analysis'):
            pdp_view(d,target,rep)
    else:
        st.caption('Selective PDP is available only for the supported 2024 XGBoost annual and carry-forward cohorts.')
    with st.expander('Explainability Method Feasibility'):
        table(d.table(XC,'original_method_status'),'original_method_status')
        table(d.table(XC,'supplementary_method_status'),'supplementary_method_status')
    with st.expander('Fitted feature provenance'):
        fitted_view(d,target,model,rep)

def explain_summary(d,target,m,r,g,p):
    base=m in ('naive','arima');ensemble=m.startswith('xgboost+')
    if base:
        section('Univariate structural diagnostics','Naive and ARIMA use target history, not the learned models’ predictor set.')
        z=atlas_filter(d.table(XC,'baseline_geographical'),target,g,p,m)
        table(z,'baseline_geo')
        return
    if m=='xgboost' or ensemble:
        section('Architecture-Appropriate SHAP Attribution' if not ensemble else 'Weighted XGBoost Branch SHAP','Signed net contribution aggregates positions before taking absolute values. Not a causal effect.' if not ensemble else 'Only the weighted XGBoost branch, not a full-ensemble attribution.')
        f='ridge_xgboost_branch_shap_summary' if ensemble else 'shap_channel_summary'
        z=atlas_filter(d.table(XC,f),target,g,p,m,r)
        kind=picker(['All channels',*z.category.unique()], 'Feature category','xai_category',lambda x:x.replace('_',' ').capitalize())
        if kind!='All channels':z=z.loc[z.category.eq(kind)]
        z=z.sort_values('rank_absolute_net',na_position='last')
        v=z.loc[z.retained_forecasts.gt(0)].head(12)
        if not v.empty:figure('shap_channel', charts.ranked, v, 'feature_id', 'mean_absolute_net_pp', 'Mean absolute net SHAP (pp)', [charts.TEAL if x.startswith('engineered') else charts.BLUE for x in v.category])
        table(z,'shap_channel_summary',['feature_id','category','n_forecasts','retained_forecasts','mean_signed_pp','mean_absolute_net_pp','mean_absolute_position_mass_pp','rank_absolute_net'],details='Complete channel-level attributions')
        cat=atlas_filter(d.table(XC,'shap_category_summary'),target,g,p,m,r).sort_values('mean_absolute_net_pp',ascending=False)
        table(cat,'shap_categories',['category','retained_forecasts','n_forecasts','mean_signed_pp','mean_absolute_net_pp','mean_absolute_position_mass_pp'],details='Attribution by feature category')
        st.caption('Category contributions are signed sums before absolute aggregation. Small net attribution may reflect cancellation across temporal positions.')
    section('Structurally Coherent Historical Perturbation','Source histories are perturbed coherently, including dependent engineered channels. This is not conventional PFI and not a separate attribution to each engineered feature.')
    ds=atlas_filter(d.table(XC,'donor_sensitivity_geographical'),target,g,p,m,r)
    outcome=picker(['forecast_response','observed_loss'],'Sensitivity outcome','donor_outcome',lambda x:x.replace('_',' ').capitalize())
    basis=picker(['all_eligible_indicators_matched','indicator_matched'],'Support basis','donor_basis',lambda x:'Common eligible-indicator support' if x.startswith('all_') else 'Indicator-specific matched support')
    z=filter_rows(ds,outcome_scope=outcome,support_basis=basis)
    metric='mean_abs_response_pp' if outcome=='forecast_response' else 'mean_delta_rmse_pp'
    v=z.loc[z.status.eq('supported')].dropna(subset=[metric])
    if basis=='all_eligible_indicators_matched' and v.rank_on_common_support.notna().all():
        v=v.sort_values('rank_on_common_support')
    else:
        st.caption('Descriptive estimates in source-indicator order; no cross-indicator ranking is asserted for this selection.')
    if not v.empty:figure('donor_sensitivity', charts.ranked, v, 'feature_id', metric, 'Mean absolute forecast response (pp)' if outcome=='forecast_response' else 'Mean RMSE change (pp)')
    else:st.info('No supported estimate for this selection.')
    table(z,'donor_geo',['feature_id','status','potential_forecasts','n_forecasts','n_years','n_countries',metric,'rank_on_common_support'],details='Historical perturbation estimates and sample coverage')
    st.caption('Indicator-specific support can differ. Rankings require common support and at least three historical years.')
    if m in ('attention_lstm','xgboost+attention_lstm'):
        section('Temporal Attention Diagnostics','Attention mass across relative valid sequence positions; not feature importance. For a stack, this is the Attention-LSTM constituent.')
        a=atlas_filter(d.table(XC,'attention_geographical'),target,g,p,representation=r)
        table(a,'attention_geo',['relative_position_quartile','n_forecasts','n_years','weight','uniform_mass'])
        figure('attention_mass', charts.line, a, 'relative_position_quartile', 'weight', 'Mean attention mass', 'Relative position quartile')
    if ensemble:
        section('Stacked Ensemble Decomposition','Signed contributions of both constituent forecasts and the intercept; not causal effects.')
        z=atlas_filter(d.table(XC,'ridge_geographical'),target,g,p,m,r)
        table(z,'ridge_geo')

def explain_local(d,a):
    m,r=a.model,a.representation
    if m in ('naive','arima'):
        section('Target-history diagnostics')
        table(filter_rows(d.table(XC,'baseline_local'),model_id=a.model_id,sample_id=a.sample_id),'baseline_local')
        return
    ensemble=m.startswith('xgboost+')
    if m=='xgboost' or ensemble:
        section('Local SHAP Attribution','Weighted XGBoost branch only.' if ensemble else 'Reference prediction plus signed channel contributions reconstructs the fitted XGBoost forecast.')
        f='ridge_xgboost_branch_shap_local' if ensemble else 'shap_channel_local'
        z=filter_rows(d.table(XC,f),model_id=a.model_id,sample_id=a.sample_id)
        z=z.assign(magnitude=z.net_shap_pp.abs()).sort_values('magnitude',ascending=False)
        if not z.empty:
            v=z.loc[z.retained].head(12)
            if not v.empty:figure('local_signed_shap', charts.ranked, v, 'feature_id', 'net_shap_pp', 'Signed net SHAP (pp)', [charts.TEAL if v>=0 else charts.ORANGE for v in v.net_shap_pp])
            ref='branch_reference_pp' if ensemble else 'reference_pp'
            st.write(f'Reference: {z[ref].iloc[0]:.6f}'+(' pp' if ensemble else '%')+f'; sum of signed channel contributions: {z.net_shap_pp.sum():.6f} pp; reconstructed '+('weighted branch contribution' if ensemble else 'forecast')+f': {z[ref].iloc[0]+z.net_shap_pp.sum():.6f}'+(' pp' if ensemble else '%')+'.')
            table(z,'local_shap',['feature_id','category','retained','net_shap_pp','position_mass_pp','terminal_shap_pp','earlier_valid_shap_pp','padding_shap_pp'],details='Complete local channel attributions')
        else:st.warning('No local attribution rows matched the selected forecast identity.')
    section('Historical Perturbation of Source Histories')
    # Use the published local response rows for all applicable learned systems and stacks.
    z=filter_rows(d.table(XA,'donor_responses'),model=m,sample_id=a.sample_id,representation=r)
    if z.empty:st.info('No local donor response rows in the original publication for this selection. Use the audited geographical donor summaries; local values are not fabricated.')
    else:
        z=z.assign(response_pp=z.perturbed_prediction-z.original_prediction)
        table(z,'local_donor',['group','donor_year','repetition','affected_retained_channel','input_changed','original_prediction','perturbed_prediction','response_pp'])
    if m=='attention_lstm' or m=='xgboost+attention_lstm':
        section('Local temporal attention','Attention weights are not attribution.')
        mid=a.model_id
        if ensemble:
            rr=filter_rows(d.table(XA,'ridge_contributions_verified'),fit_id=a.model_id,sample_id=a.sample_id)
            mid=rr.iloc[0].constituent_model_id
        z=filter_rows(d.table(XA,'attention_local'),model_id=mid,sample_id=a.sample_id)
        table(z,'local_attention',['relative_position_quartile','weight','valid_steps','uniform_mass'])
    if ensemble:
        section('Local Stacked Ensemble Decomposition')
        rr=filter_rows(d.table(XA,'ridge_contributions_verified'),fit_id=a.model_id,sample_id=a.sample_id)
        table(rr,'local_ridge',['intercept','xgboost_contribution','constituent_contribution','prediction','xgboost_prediction','constituent_prediction','alpha','n_fit','n_fit_years'])
        if m=='xgboost+arima':
            cid=rr.iloc[0].constituent_model_id
            table(filter_rows(d.table(XC,'baseline_local'),model_id=cid,sample_id=a.sample_id),'local_arima_constituent')

def pdp_view(d,target,representation):
    st.caption('Selective 2024 XGBoost partial dependence on supported historical cohorts only; not a whole-region or causal result.')
    q=filter_rows(d.table(XP,'pdp_summary'),target=target,representation=representation)
    opts=list(q[['representation','group']].drop_duplicates().itertuples(index=False,name=None))
    if opts:
        r,g=picker(opts,'Available PDP analysis','pdp_select',lambda v:REP[v[0]]+' | '+v[1].replace('_',' '))
        z=filter_rows(q,representation=r,group=g)
        figure('selective_pdp', charts.line, z, 'grid_value', 'mean_prediction_pp', 'Mean prediction (%)', 'FDI net inflows (% of GDP)' if g=='fdi_inflows' else 'Current account balance (current US$)')
        table(z,'pdp_summary')
        cov=filter_rows(d.table(XP,'pdp_cohort_feasibility'),target=target,group=g,target_year=2024)
        table(cov,'pdp_feasibility')

def fitted_view(d,target,m,r):
    if m in ('naive','arima'):
        st.write('The statistical systems use univariate target history. Multivariate engineered channels do not apply.');return
    y=picker(YEARS,'Fitted forecast target year','feature_year')
    if m.startswith('xgboost+'):
        q=filter_rows(d.table(XC,'ensemble_feature_provenance'),ensemble=m,target=target,representation=r,target_year=y)
        table(q,'ensemble_feature_provenance')
    else:
        q=filter_rows(d.table(XC,'fitted_feature_audit'),model=m,target=target,representation=r,target_year=y)
        table(q,'fitted_channel_audit')
    st.caption('Retention is a record of the fitted input schema, not evidence that a feature is influential or statistically significant.')

def methodology(d,target):
    section('Chronological Evaluation Protocol')
    st.markdown('**Principal evaluation.** Three expanding-window development folds (2003–2008), followed by 15 annual rolling-origin evaluation years (2010–2024). The study compares annual-engineered, carry-forward and linear-interpolation representations using a common annual target and historically eligible reference years. Naive and ARIMA operate on univariate annual histories.')
    section('Evaluation Metrics and Research Limitations')
    st.markdown('**Interpretation.** The study uses year-balanced RMSE, MAE, MAPE and weighted R². Income groups are fixed retrospective FY2026 classifications, not historical income transitions. Model architecture and information sets differ; the evidence does not isolate architecture alone. Paired loss differences and leave-one-year-out sensitivity are descriptive.')
    section('Architecture-Appropriate Explainability')
    st.markdown('**Explainability.** Tree SHAP, coherent historical donor sensitivity, selective partial dependence and model-specific diagnostics. Conventional PFI and unrestricted PDP are not claimed where support is inadequate. Attribution and sensitivity are not causality.')
    table(d.table(XC,'supplementary_method_status'),'method_coverage')
    section('Experimental Reproducibility')
    st.write('All displayed research tables are checked against their publication manifests. Historical forecasts have been reproduced and verified within the established numerical tolerance. The application preserves the original forecasting results and model selection.')
    st.code('Principal run: '+RUN+'\nEvaluation: '+EVAL+'\nTolerance: rtol='+str(RTOL)+', atol='+str(ATOL),language=None)
    with st.expander('Publication identifiers and numerical reproduction'):
        table(pd.DataFrame(PINS.items(),columns=['Publication','SHA-256']),'manifest_pins')
        v=d.reproduction.groupby('model').absolute_difference_pp.agg(['count','max']).reset_index()
        table(v,'reproduction_coverage')
    if st.button('Run full archived evidence audit',key='full_audit'):
        with st.spinner('Rechecking publication files, evaluation metrics, Ridge and IMF evidence...'):
            try:st.json(d.audit())
            except Exception:
                logging.exception('Evidence audit failed')
                st.error('Evidence verification failed.')
    st.caption('Historical reproduction verifies consistency with saved research artefacts, not actual historical data-release timing or prospective forecasting ability.')
    with st.expander('Methodological references'):
        st.markdown('Tashman, L. J. (2000). Out-of-sample tests of forecasting accuracy: an analysis and review. *International Journal of Forecasting*, 16(4), 437–450. [DOI](https://doi.org/10.1016/S0169-2070(00)00065-0).')
        st.markdown('Lundberg, S. M., et al. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, 2, 56–67. [DOI](https://doi.org/10.1038/s42256-019-0138-9).')
