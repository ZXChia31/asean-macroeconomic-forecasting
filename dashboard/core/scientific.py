"""Accepted Notebook 13 evaluation routines reused without formula changes."""
from itertools import product
import json
import numpy as np
import pandas as pd
from .evidence import require
COUNTRIES=('BRN','KHM','IDN','LAO','MYS','MMR','PHL','SGP','THA','VNM')
TARGETS=('gdp_growth','inflation')
YEARS=tuple(range(2010,2025))
REPS=('annual','carry_forward','linear_interpolation')
LEARNED=('xgboost','lstm','attention_lstm')
ENSEMBLES=('xgboost+lstm','xgboost+arima','xgboost+attention_lstm')
SYSTEMS={'naive':('annual_native',),'arima':('annual_native',),**{m:REPS for m in (*LEARNED,*ENSEMBLES)}}
CONFIGS=tuple((m,r) for m,rs in SYSTEMS.items() for r in rs)
GROUPS={'High income':('BRN','SGP'),'Upper-middle income':('IDN','MYS','THA'),
        'Lower-middle income':('KHM','LAO','MMR','PHL','VNM')}
LABELS={'naive':'Naive persistence','arima':'ARIMA','xgboost':'XGBoost','lstm':'LSTM','attention_lstm':'Attention-LSTM',
        'xgboost+lstm':'XGBoost + LSTM','xgboost+arima':'XGBoost + ARIMA','xgboost+attention_lstm':'XGBoost + Attention-LSTM'}
REPNAMES={'annual_native':'Annual-native','annual':'Annual','carry_forward':'CF','linear_interpolation':'LI'}
TNAMES={'gdp_growth':'GDP growth','inflation':'Inflation'}
KEY=['model','representation','country_code','target','target_year']
ID=['sample_id','country_code','target','target_year']

def validate_forecasts(f):
    require(set(KEY+['sample_id','nominal_origin_year','max_reference_year','mode','status','prediction','reason','model_id'])<=set(f),'Forecast schema mismatch')
    exp={(m,r,c,t,k) for m,r in CONFIGS for c,t,k in product(COUNTRIES,TARGETS,YEARS)}
    require(len(f)==6000 and not f.duplicated(KEY).any() and set(f[KEY].itertuples(index=False,name=None))==exp,'Incomplete or duplicated forecast grid')
    require(f.sample_id.tolist()==[f'{c}:{t}:{k}' for c,t,k in f[['country_code','target','target_year']].itertuples(index=False,name=None)],'Identity mismatch')
    require(f.nominal_origin_year.eq(f.target_year-1).all() and f.max_reference_year.eq(f.target_year-2).all() and f['mode'].eq('principal').all(),'Chronology mismatch')
    valid=f.status.eq('valid')
    require(f.status.isin(['valid','unavailable']).all() and valid.eq(f.prediction.notna()).all() and np.isfinite(f.loc[valid,'prediction']).all(),'Forecast status/value mismatch')
    require(f.loc[valid,'reason'].fillna('').eq('').all() and f.loc[valid,'model_id'].fillna('').ne('').all() and f.loc[~valid,'reason'].fillna('').ne('').all() and f.loc[~valid,'model_id'].fillna('').eq('').all(),'Forecast lineage mismatch')
    require('observed_target' not in f,'Principal forecast file contains observed outcomes')

def validate_learned_registry(f,idx,fixed):
    # Notebook 12: spec['key'] is the physical principal fit; spec['task_id']
    # identifies the frozen developmental selection and repeats across origins.
    physical={f'{m}_{k}_{t}_{r}' for m,k,t,r in product(LEARNED,YEARS,TARGETS,REPS)}
    require(len(idx)==len(physical)==270 and idx.model_id.is_unique and set(idx.model_id)==physical,
            'Learned physical fit registry mismatch')
    require(idx.model_id.tolist()==[f'{m}_{k}_{t}_{r}' for m,k,t,r in idx[['model','target_year','target','representation']].itertuples(index=False,name=None)],
            'Learned model ID does not encode its declared configuration and origin')
    require(idx['mode'].eq('principal').all() and idx.seed.eq(42).all() and idx.selection_cutoff.eq(2008).all()
            and idx.screening_origin.eq(2008).all() and idx.internal_target_year.eq(idx.target_year-2).all()
            and idx.max_fitting_label_year.le(idx.target_year-3).all(),'Learned model chronology mismatch')
    group_keys={(m,t,g) for m,t,g in product(LEARNED,TARGETS,('annual','paired_weekly'))}
    require(len(fixed)==12 and not fixed.duplicated(['model','target','selection_group']).any()
            and set(fixed[['model','target','selection_group']].itertuples(index=False,name=None))==group_keys
            and fixed.seed.eq(42).all()
            and fixed.task_id.tolist()==[f'development_{t}_{g}' for t,g in fixed[['target','selection_group']].itertuples(index=False,name=None)]
            and fixed.selected_trial.between(0,49).all() and fixed.selected_trial.mod(1).eq(0).all(),
            'Frozen development selection registry mismatch')
    selected=fixed.set_index(['model','target','selection_group'],verify_integrity=True)
    flearn=f[f.model.isin(LEARNED)]
    # Include development task ID in the lineage join, without demanding uniqueness of that ID.
    link=['model_id','model','representation','target','target_year','task_id']
    require(len(flearn)==2700 and len(flearn.merge(idx[link],on=link,validate='many_to_one'))==len(flearn),
            'Principal forecast to learned fit/development selection linkage mismatch')
    require(flearn.groupby('model_id').size().reindex(idx.model_id).eq(10).all(),
            'Learned fit does not account for exactly ten country forecasts')
    for a in idx.itertuples(index=False):
        g='annual' if a.representation=='annual' else 'paired_weekly'
        z=selected.loc[(a.model,a.target,g)]
        require(a.task_id==z.task_id and a.selected_trial==z.selected_trial
                and json.loads(a.params)==json.loads(z.params),
                'Frozen learned task/configuration mismatch: '+a.model_id)
        fit=json.loads(a.fitting_sample_ids); early=json.loads(a.early_stop_sample_ids)
        require(len(fit)==a.fitting_examples and len(early)==a.early_stop_examples
                and len(set(fit))==len(fit) and len(set(early))==len(early) and bool(fit) and bool(early)
                and not (set(fit)&set(early)),'Learned fitting membership mismatch: '+a.model_id)
        for ids,cut,exact in [(fit,a.target_year-3,False),(early,a.target_year-2,True)]:
            require(all(s.split(':')[0] in COUNTRIES and s.split(':')[1]==a.target
                and (int(s.split(':')[2])==cut if exact else int(s.split(':')[2])<=cut) for s in ids),
                'Learned member chronology mismatch: '+a.model_id)
        require(max(int(s.split(':')[2]) for s in fit)==a.max_fitting_label_year,
                'Stored fitting-label cutoff differs from actual membership: '+a.model_id)

def metrics(q,pred='prediction'):
    # q contains valid, observed, unique country-year pairs for one target/configuration.
    n=len(q); years=q.target_year.nunique()
    empty=dict(n=n,n_years=years,n_countries=q.country_code.nunique(),rmse_pp=np.nan,mae_pp=np.nan,mape_pct=np.nan,r2=np.nan,
        mape_n=0,mape_n_years=0,mape_zero_excluded=0,min_abs_nonzero_actual=np.nan)
    if not n: return empty
    require(not q.duplicated(['country_code','target_year']).any() and q.target.nunique()==1,'Invalid metric support')
    y=q.observed_target.to_numpy(float); p=q[pred].to_numpy(float)
    require(np.isfinite(y).all() and np.isfinite(p).all(),'Nonfinite metric inputs')
    e=y-p
    w=1/(years*q.groupby('target_year').target_year.transform('size').to_numpy(float))
    np.testing.assert_allclose(w.sum(),1.,rtol=0,atol=1e-12)
    mse=float(w@np.square(e)); mae=float(w@np.abs(e)); mu=float(w@y)
    den=float(w@np.square(y-mu))
    r2=np.nan if np.all(y==y[0]) else 1-mse/den
    nz=y!=0
    if nz.any():
        z=q.loc[nz]; ny=z.target_year.nunique()
        w2=1/(ny*z.groupby('target_year').target_year.transform('size').to_numpy(float))
        mape=float(100*(w2@np.abs(e[nz]/y[nz]))); minimum=float(np.min(np.abs(y[nz])))
    else: ny=0; mape=minimum=np.nan
    require(np.isfinite(mse) and np.isfinite(mae) and (not nz.any() or np.isfinite(mape)) and (np.all(y==y[0]) or np.isfinite(r2)),'Nonfinite metric calculation')
    # Independent annual aggregation for primary and MAE calculations.
    audit=pd.DataFrame({'year':q.target_year.to_numpy(),'sq':e**2,'abs':np.abs(e)}).groupby('year').mean()
    np.testing.assert_allclose([mse,mae],audit.mean().to_numpy(),rtol=1e-12,atol=1e-12)
    return dict(empty,rmse_pp=np.sqrt(mse),mae_pp=mae,mape_pct=mape,r2=r2,
        mape_n=int(nz.sum()),mape_n_years=ny,mape_zero_excluded=int((~nz).sum()),min_abs_nonzero_actual=minimum)

def groups_by_config(q):
    return {(m,r):q[(q.model==m)&(q.representation==r)] for m,r in CONFIGS}

def performance(q):
    rows=[]; support=[]
    for t in TARGETS:
        qt=q[q.target.eq(t)]
        for scope,group,cs in [('regional','ASEAN-10',COUNTRIES),*[( 'income_group',g,cs) for g,cs in GROUPS.items()],*[('country',c,(c,)) for c in COUNTRIES]]:
            sub=qt[qt.country_code.isin(cs)]
            cfg=groups_by_config(sub)
            available={key:tab[tab.scorable] for key,tab in cfg.items()}
            common=set.intersection(*(set(a.sample_id) for a in available.values()))
            observed=int(sub[['sample_id','target_observed']].drop_duplicates().target_observed.sum())
            for sid in sorted(common): support.append(dict(target=t,scope=scope,stratum=group,sample_id=sid))
            for key,a in available.items():
                m,r=key
                # Available metrics by regional configuration; subgroup comparisons use identical common support.
                modes=('available','common') if scope=='regional' else ('common',)
                for mode in modes:
                    b=a if mode=='available' else a[a.sample_id.isin(common)]
                    require(mode!='common' or set(b.sample_id)==common,'Common support changed')
                    rows.append(dict(target=t,scope=scope,stratum=group,support=mode,model=m,representation=r,
                         potential=len(cfg[key]),valid_forecasts=int(cfg[key].status.eq('valid').sum()),observed_outcomes=observed,**metrics(b)))
    p=pd.DataFrame(rows)
    p['rmse_rank']=np.nan
    mask=p.support.eq('common')&p.rmse_pp.notna()
    p.loc[mask,'rmse_rank']=p.loc[mask].groupby(['target','scope','stratum']).rmse_pp.rank(method='min')
    return p,pd.DataFrame(support)

def comparison_plan():
    rows=[]
    def add(family,a,b):
        require(a in CONFIGS and b in CONFIGS and a!=b,'Invalid comparison')
        rows.append(dict(comparison_id=f'C{len(rows)+1:02d}',family=family,model_a=a[0],representation_a=a[1],model_b=b[0],representation_b=b[1]))
    for m in (*LEARNED,*ENSEMBLES):
        add('primary_li_minus_cf',(m,'linear_interpolation'),(m,'carry_forward'))
    for m in (*LEARNED,*ENSEMBLES):
        for r in REPS[1:]: add('weekly_minus_annual',(m,r),(m,'annual'))
    for m,r in product(ENSEMBLES,REPS):
        other=m.split('+')[1]
        add('ensemble_minus_constituent',(m,r),('xgboost',r))
        add('ensemble_minus_constituent',(m,r),(other,'annual_native' if other=='arima' else r))
    for m,r in product(ENSEMBLES[1:],REPS):
        add('alternative_minus_reference_ensemble',(m,r),(ENSEMBLES[0],r))
    for m,r in product(LEARNED,REPS):
        for b in ('naive','arima'): add('learned_minus_univariate_baseline',(m,r),(b,'annual_native'))
    add('arima_minus_naive',('arima','annual_native'),('naive','annual_native'))
    require(len(rows)==61 and sum(a['family']=='primary_li_minus_cf' for a in rows)==6,'Comparison family mismatch')
    return pd.DataFrame(rows)
PLAN=comparison_plan()

def paired(q,plan=PLAN):
    summaries=[]; annual=[]; loo=[]; memberships=[]
    for t in TARGETS:
        cfg=groups_by_config(q[q.target.eq(t)&q.scorable])
        for s in plan.to_dict('records'):
            a=cfg[s['model_a'],s['representation_a']][ID+['observed_target','prediction']]
            b=cfg[s['model_b'],s['representation_b']][ID+['observed_target','prediction']]
            p=a.merge(b,on=ID,validate='one_to_one',suffixes=('_a','_b'))
            require(set(p.sample_id)==set(a.sample_id)&set(b.sample_id),'Pair support mismatch')
            require(p.observed_target_a.eq(p.observed_target_b).all(),'Mismatched observed targets')
            p=p.rename(columns={'observed_target_a':'observed_target'}).drop(columns='observed_target_b')
            p['loss_a']=(p.observed_target-p.prediction_a)**2; p['loss_b']=(p.observed_target-p.prediction_b)**2
            base=dict(target=t,**s)
            ma,mb=metrics(p,'prediction_a'),metrics(p,'prediction_b')
            z=p.groupby('target_year',sort=True).agg(n_countries=('sample_id','size'),loss_a=('loss_a','mean'),loss_b=('loss_b','mean')).reset_index()
            z['difference']=z.loss_a-z.loss_b
            require(len(z)==ma['n_years']==mb['n_years'],'Paired year count mismatch')
            d=z.difference.to_numpy(float); n=len(d); mean=float(d.mean()) if n else np.nan
            if n: np.testing.assert_allclose(mean,ma['rmse_pp']**2-mb['rmse_pp']**2,rtol=1e-10,atol=1e-10)
            leave=[]
            for i,row in z.iterrows():
                val=float(np.delete(d,i).mean()) if n>1 else np.nan
                leave.append(val)
                loo.append(dict(target=t,comparison_id=s['comparison_id'],omitted_year=int(row.target_year),remaining_years=n-1,mean_difference=val))
            signs=np.sign(d); finite=[v for v in leave if np.isfinite(v)]
            summaries.append(dict(**base,n_a_available=len(a),n_b_available=len(b),n_matched=len(p),n_years=n,
                rmse_a_pp=ma['rmse_pp'],rmse_b_pp=mb['rmse_pp'],mae_a_pp=ma['mae_pp'],mae_b_pp=mb['mae_pp'],
                mape_a_pct=ma['mape_pct'],mape_b_pct=mb['mape_pct'],r2_a=ma['r2'],r2_b=mb['r2'],
                mape_n=ma['mape_n'],mape_n_years=ma['mape_n_years'],mape_zero_excluded=ma['mape_zero_excluded'],
                mean_difference=mean,years_a_lower=int((signs<0).sum()),years_b_lower=int((signs>0).sum()),years_tied=int((signs==0).sum()),
                loo_min=min(finite) if finite else np.nan,loo_max=max(finite) if finite else np.nan,
                loo_sign_reversal=bool(any(np.sign(v)*np.sign(mean)<0 for v in finite)),inference='descriptive_only'))
            for row in z.to_dict('records'): annual.append(dict(target=t,comparison_id=s['comparison_id'],**row))
            for row in p[ID+['loss_a','loss_b']].to_dict('records'):
                memberships.append(dict(comparison_id=s['comparison_id'],**row))
    return tuple(pd.DataFrame(v) for v in (summaries,annual,loo,memberships))
