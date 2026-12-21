"""Dashboard boundary numerical and identity checks using accepted publications."""
import json
import numpy as np
import pandas as pd
from .evidence import require
from .scientific import (SYSTEMS,KEY,GROUPS,validate_forecasts,validate_learned_registry,performance)

def checked_forecasts(e):
    f=e.table('principal_forecasts','principal_forecasts.csv')
    idx=e.table('principal_forecasts','learned_model_index.csv')
    fixed=e.table('principal_forecasts','frozen_learned_configurations.csv')
    q=e.table('principal_evaluation','scored_forecasts.csv')
    validate_forecasts(f)
    validate_learned_registry(f,idx,fixed)
    require(f.status.eq('valid').all() and len(q)==6000,'Principal coverage')
    keys=KEY+['sample_id','model_id','nominal_origin_year','max_reference_year','status']
    x=q.merge(f[keys+['prediction']],on=keys,validate='one_to_one',suffixes=('','_archived'))
    require(len(x)==6000,'Scored/forecast identity mismatch')
    np.testing.assert_array_equal(x.prediction,x.prediction_archived)
    require(q.target_observed.eq(q.observed_target.notna()).all() and q.scorable.eq(q.target_observed&q.status.eq('valid')).all(),'Scorable status')
    require(q.scorable.sum()==5900 and q.groupby('sample_id').observed_target.nunique(dropna=False).eq(1).all(),'Outcome support')
    missing=q.loc[~q.scorable,'sample_id'].unique()
    require(set(missing)=={f'MMR:inflation:{y}' for y in range(2020,2025)},'Missing outcome identity')
    require(q.income_group.eq(q.country_code.map({c:g for g,cs in GROUPS.items() for c in cs})).all(),'Income group mapping')
    err=np.where(q.scorable,q.observed_target-q.prediction,np.nan)
    for field,v in [('error',err),('squared_error',err**2),('absolute_error',np.abs(err))]:
        np.testing.assert_allclose(q[field],v,rtol=0,atol=0,equal_nan=True)
    return f,idx,fixed,q

def verify_metrics(e,q):
    calculated,support=performance(q)
    expected=e.table('principal_evaluation','configuration_metrics.csv')
    keys=['target','scope','stratum','support','model','representation']
    j=expected.merge(calculated,on=keys,validate='one_to_one',suffixes=('_recorded','_recomputed'))
    require(len(j)==len(expected)==len(calculated),'Metric grid differs')
    errors={}
    for col in expected.columns.difference(keys):
        if col=='rmse_rank': # ranks are exact ordinal values, including unavailable
            np.testing.assert_array_equal(j[col+'_recorded'],j[col+'_recomputed'])
        else:
            a=j[col+'_recorded'].to_numpy(float);b=j[col+'_recomputed'].to_numpy(float)
            np.testing.assert_allclose(a,b,rtol=1e-11,atol=1e-11,equal_nan=True,err_msg=col)
            good=np.isfinite(a)&np.isfinite(b)
            errors[col]=float(np.max(np.abs(a[good]-b[good]))) if good.any() else None
    accepted=e.table('principal_evaluation','common_support_membership.csv')
    k=['target','scope','stratum','sample_id']
    require(not accepted.duplicated(k).any() and not support.duplicated(k).any() and set(accepted[k].itertuples(index=False,name=None))==set(support[k].itertuples(index=False,name=None)),'Common support identity mismatch')
    return {'metric_rows':len(j),'common_membership_rows':len(support),'max_abs_differences':errors}

def verify_ridge(e,f):
    contrib=e.table('principal_forecasts','ridge_contributions.csv')
    ridge=e.table('principal_forecasts','ridge_fit_index.csv')
    require(len(ridge)==270 and ridge.fit_id.is_unique and len(contrib)==2700,'Ridge coverage')
    require(ridge.status.eq('valid').all() and ridge.fitting_cutoff.eq(ridge.forecast_target_year-2).all(),'Ridge fit chronology')
    for label in ('xgboost','constituent'):
        j=contrib.merge(f[['sample_id','model_id','prediction']],left_on=['sample_id',label+'_model_id'],right_on=['sample_id','model_id'],validate='many_to_one',suffixes=('','_archived'))
        require(len(j)==len(contrib),'Constituent linkage')
        np.testing.assert_array_equal(j[label+'_prediction'],j.prediction_archived)
    rc=contrib.merge(ridge,on=['fit_id','ensemble','target','representation'],validate='many_to_one',suffixes=('','_fit'))
    require(len(rc)==2700 and rc.target_year.eq(rc.forecast_target_year).all() and rc.fitting_cutoff.eq(rc.target_year-2).all(),'Ridge origin mismatch')
    np.testing.assert_array_equal(rc.intercept,rc.intercept_fit)
    for label in ('xgboost','constituent'):
        require(rc['scale_'+label].gt(0).all(),'Invalid meta-input scaling')
        np.testing.assert_allclose(rc[label+'_contribution'],(rc[label+'_prediction']-rc['mean_'+label])/rc['scale_'+label]*rc['coefficient_'+label],rtol=1e-10,atol=1e-10)
    np.testing.assert_allclose(rc.prediction,rc.intercept+rc.xgboost_contribution+rc.constituent_contribution,rtol=1e-10,atol=1e-10)
    rf=f[f.model.str.startswith('xgboost+')].merge(rc,left_on=['model_id','model','sample_id','target','representation','target_year'],right_on=['fit_id','ensemble','sample_id','target','representation','target_year'],validate='one_to_one',suffixes=('','_ridge'))
    require(len(rf)==2700,'Ridge principal forecast identity')
    np.testing.assert_array_equal(rf.prediction,rf.prediction_ridge)
    return rc

def audit_archived(e):
    inventory=e.verify_display_inventory()
    f,idx,fixed,q=checked_forecasts(e)
    met=verify_metrics(e,q)
    rc=verify_ridge(e,f)
    return {'verified_tables':int(inventory.kind.eq('table').sum()),'verified_figures':int(inventory.kind.eq('figure').sum()),
            'forecast_rows':len(f),'scorable_rows':int(q.scorable.sum()),'learned_models':len(idx),
            'ridge_forecasts':len(rc),**met,'paired_tables':verify_paired(e,q),'imf_tables':verify_imf(e,q)}

def compare_table(a,b,keys,label):
    require(set(a.columns)==set(b.columns),'Schema mismatch '+label)
    require(not a.duplicated(keys).any() and not b.duplicated(keys).any(),'Duplicate keys '+label)
    j=a.merge(b,on=keys,validate='one_to_one',suffixes=('_original','_audit'))
    require(len(j)==len(a)==len(b),'Coverage mismatch '+label)
    for col in a.columns.difference(keys):
        x,y=j[col+'_original'],j[col+'_audit']
        if pd.api.types.is_numeric_dtype(x) and not pd.api.types.is_bool_dtype(x):
            np.testing.assert_allclose(x.to_numpy(float),y.to_numpy(float),rtol=1e-10,atol=1e-10,equal_nan=True,err_msg=label+'/'+col)
        else:
            require(x.fillna('').astype(str).eq(y.fillna('').astype(str)).all(),'Value mismatch '+label+'/'+col)
    return len(j)

def verify_paired(e,q):
    from .scientific import paired,PLAN
    recorded=e.table('principal_evaluation','comparison_protocol.csv')
    compare_table(recorded,PLAN,['comparison_id'],'comparison protocol')
    names=['paired_comparisons.csv','paired_annual_losses.csv','leave_one_year_out.csv','paired_support_membership.csv']
    keys=[['target','comparison_id'],['target','comparison_id','target_year'],['target','comparison_id','omitted_year'],['target','comparison_id','sample_id']]
    return {n:compare_table(e.table('principal_evaluation',n),a,k,n) for n,a,k in zip(names,paired(q,PLAN),keys)}

def verify_imf(e,q):
    from .scientific import metrics,CONFIGS,TARGETS,COUNTRIES
    r=e.table('imf_benchmarking','matched_forecast_register.csv')
    require(len(r)==6000,'IMF forecast register grid')
    keys=['sample_id','model','representation']
    z=r.merge(q[keys+['prediction','observed_target','country_code','target','target_year','nominal_origin_year','max_reference_year']],on=keys,validate='one_to_one',suffixes=('','_principal'))
    require(len(z)==6000,'IMF principal forecast linkage')
    for col in ['prediction','observed_target','target_year','nominal_origin_year','max_reference_year']:
        np.testing.assert_array_equal(z[col],z[col+'_principal'])
    for col in ['country_code','target']:require(z[col].eq(z[col+'_principal']).all(),'IMF identity '+col)
    results=[];annual=[];countries=[]
    for t in TARGETS:
        for support in ('main','explicit_calendar_only'):
            s=r[r.target.eq(t)&r.benchmark_eligible]
            if support=='explicit_calendar_only':s=s[s.period_status.eq('explicit_calendar')]
            shared=s[s.model.eq('naive')&s.representation.eq('annual_native')]
            im=metrics(shared,'forecast_value')
            results.append(dict(target=t,support=support,model='imf_weo',representation='institutional',**im,
                rmse_difference_pp=0. if len(shared) else np.nan,mae_difference_pp=0. if len(shared) else np.nan,
                mean_squared_loss_difference_pp2=0. if len(shared) else np.nan,years_research_lower=0,years_imf_lower=0,years_tied=im['n_years'],loyo_min_pp2=np.nan,loyo_max_pp2=np.nan))
            for m,rep in CONFIGS:
                v=s[s.model.eq(m)&s.representation.eq(rep)]
                require(set(v.sample_id)==set(shared.sample_id),'IMF matched support differs')
                mm=metrics(v);d=pd.DataFrame()
                if len(v):
                    np.testing.assert_allclose(v.research_error,v.observed_target-v.prediction,rtol=1e-12,atol=1e-12)
                    np.testing.assert_allclose(v.imf_error,v.observed_target-v.forecast_value,rtol=1e-12,atol=1e-12)
                    d=v.assign(research_sq=v.research_error**2,imf_sq=v.imf_error**2).groupby('target_year').agg(n=('sample_id','size'),research_mse=('research_sq','mean'),imf_mse=('imf_sq','mean')).reset_index()
                    d['difference_pp2']=d.research_mse-d.imf_mse
                    diff=float(d.difference_pp2.mean());lo=(d.difference_pp2.sum()-d.difference_pp2)/(len(d)-1) if len(d)>1 else pd.Series(dtype=float)
                    counts=(int((d.difference_pp2<0).sum()),int((d.difference_pp2>0).sum()),int((d.difference_pp2==0).sum()))
                else:diff=np.nan;lo=pd.Series(dtype=float);counts=(0,0,0)
                if support=='main':
                    annual.extend(d.assign(target=t,model=m,representation=rep).to_dict('records'))
                    for c in COUNTRIES:
                        cv=v[v.country_code.eq(c)];cm=metrics(cv);ci=metrics(cv,'forecast_value')
                        countries.append(dict(country_code=c,target=t,model=m,representation=rep,n=cm['n'],research_rmse_pp=cm['rmse_pp'],imf_rmse_pp=ci['rmse_pp'],rmse_difference_pp=cm['rmse_pp']-ci['rmse_pp'],research_mae_pp=cm['mae_pp'],imf_mae_pp=ci['mae_pp']))
                results.append(dict(target=t,support=support,model=m,representation=rep,**mm,
                    rmse_difference_pp=mm['rmse_pp']-im['rmse_pp'],mae_difference_pp=mm['mae_pp']-im['mae_pp'],
                    mean_squared_loss_difference_pp2=diff,years_research_lower=counts[0],years_imf_lower=counts[1],years_tied=counts[2],loyo_min_pp2=lo.min(),loyo_max_pp2=lo.max()))
    return {n:compare_table(e.table('imf_benchmarking',n),pd.DataFrame(t),k,n) for n,t,k in [
        ('matched_benchmark_metrics.csv',results,['target','support','model','representation']),
        ('annual_paired_losses.csv',annual,['target','model','representation','target_year']),
        ('country_benchmark_metrics.csv',countries,['target','country_code','model','representation'])]}
