"""Notebook 16 exact fitted-input reconstruction routines. No model training."""
from datetime import date, timedelta
import csv
import numpy as np
import pandas as pd
from .evidence import require, read
from .scientific import COUNTRIES, TARGETS, REPS
def eligible_labels(data,k):
    # The prediction target and intervening year are never read as fitting outcomes.
    with (data/'annual_targets.csv').open(newline='',encoding='utf-8') as f:
        rows=[r for r in csv.DictReader(f) if int(r['target_year'])<=k-2]
    with (data/'wdi.csv').open(newline='',encoding='utf-8') as f:
        raw={(r['country_code'],int(r['reference_year'])):r for r in csv.DictReader(f) if int(r['reference_year'])<=k-2}
    labels=pd.DataFrame(rows)
    labels['target_year']=labels.target_year.astype(int)
    labels['observed_target']=labels.observed_target.map(lambda s:float(s) if s!='' else np.nan)
    require(labels.sample_id.is_unique and len(labels)==len(COUNTRIES)*len(TARGETS)*(k-2-1992+1),'Unexpected eligible label grid')
    require(labels.sample_id.tolist()==[f'{c}:{t}:{y}' for c,t,y in labels[['country_code','target','target_year']].itertuples(index=False,name=None)],'Eligible label identity')
    for a in labels.itertuples(index=False):
        v=raw[a.country_code,a.target_year][a.target]
        require((v=='' and pd.isna(a.observed_target) and a.target_observed=='False') or
                (v!='' and float(v)==a.observed_target and a.target_observed=='True'),'Label/raw mismatch')
    return labels.set_index('sample_id')

def fit_recurrent(X,mask,protected):
    # Fit each numeric channel only on legitimate fitting timesteps; preserve dummies exactly.
    z=X[mask]; require(len(z)>0 and not np.isinf(z).any(),'Invalid recurrent fitting data.')
    parameters=[]
    for i,is_country in enumerate(protected):
        observed=z[np.isfinite(z[:,i]),i]
        if len(observed)==0: raise ValueError('Retained channel has no observed fitting values.')
        if is_country:
            require(len(observed)==len(z) and np.isin(observed,[0.,1.]).all(),'Country channel invalid.')
            median,mean,scale=0.,0.,1.; method='identity_country'
        else:
            median=float(np.median(observed)); imputed=np.where(np.isnan(z[:,i]),median,z[:,i])
            mean=float(imputed.mean()); sd=float(imputed.std(ddof=0)); scale=sd if sd>0 else 1.
            method='median_population_standardisation'
        require(np.isfinite([median,mean,scale]).all() and scale>0,'Nonfinite preprocessing parameter.')
        parameters.append((median,mean,scale,method,len(observed),len(z)))
    return parameters

def transform(X,mask,parameters):
    # Do not impute or scale padding; force zero padding after processing valid positions.
    result=np.zeros(X.shape,dtype=np.float64)
    z=X[mask]; p=np.array([v[:3] for v in parameters],dtype=float)
    require(not np.isinf(z).any(),'Infinite value in transformation input.')
    result[mask]=(np.where(np.isnan(z),p[:,0],z)-p[:,1])/p[:,2]
    require(np.isfinite(result).all() and (result[~mask]==0).all(),'Nonfinite or nonzero padded input.')
    # Check float32 compatibility for recurrent backends, not just float64 arithmetic.
    require(np.isfinite(result.astype(np.float32)).all(),'Recurrent float32 conversion overflow.')
    return result

def final_monday(year):
    last=date(year,12,31)
    return last-timedelta(days=last.weekday())

class InputRegistry:
    def __init__(self,data):
        self.data=data
        self.parts=read(data/'chronological_partitions.csv')
        self.capacity=read(data/'configuration_capacity.csv').set_index('configuration_id')
        self.screen=read(data/'feature_screening.csv')
        self.pp=read(data/'recurrent_preprocessing.csv')
        self.registry=read(data/'feature_registry.csv')
        self.seqindex=read(data/'sequence_index.csv')
        self.seq={}
        require(self.capacity.index.is_unique and not self.screen.duplicated(['configuration_id','feature_id']).any()
            and not self.pp.duplicated(['configuration_id','feature_id']).any(),'Duplicate design configuration')
    def sequence(self,r,L):
        if (r,L) in self.seq: return self.seq[r,L]
        cfg='annual_sequence' if r=='annual' else 'weekly_sequence'
        definition=self.registry[self.registry.configuration.eq(cfg)].sort_values('feature_index').reset_index(drop=True)
        names=definition.feature_id.tolist()
        require(len(names)==(23 if r=='annual' else 34) and len(set(names))==len(names),'Candidate channel identity')
        with np.load(self.data/f'{r}_sequences.npz',allow_pickle=False) as a:
            require(a['feature_ids'].tolist()==names,'Sequence registry order mismatch')
            X,M,D,I=[a[f'L{L}_{n}'] for n in ('values','mask','dates','input_id')]
        ix=self.seqindex[(self.seqindex.representation==r)&(self.seqindex.lookback_intervals==L)&self.seqindex.structural_available].sort_values('tensor_row')
        require(I.tolist()==ix.input_id.tolist() and len(set(I))==len(I) and ix.tensor_row.tolist()==list(range(len(I)))
            and X.dtype==np.float64 and M.dtype==bool and D.dtype==np.int64 and X.shape[:2]==M.shape==D.shape
            and X.shape[2]==len(names) and np.array_equal(M.sum(1),ix.valid_timesteps)
            and np.isnan(X[~M]).all() and (D[~M]==-1).all() and not ((~M[:,:-1])&M[:,1:]).any()
            and M.any(1).all() and not np.isinf(X).any(),'Invalid sequence tensors')
        for j,key in enumerate(I):
            k=int(key.split(':')[-1]); first=final_monday(k-2-L); last=final_monday(k-2)
            days=([final_monday(y) for y in range(k-2-L,k-1)] if r=='annual' else
                  [first+timedelta(days=7*i) for i in range((last-first).days//7+1)])
            np.testing.assert_array_equal(D[j,M[j]],np.array(days,dtype='datetime64[D]').astype('int64'))
        answer=(X,M,D,{str(v):i for i,v in enumerate(I)},definition)
        self.seq[r,L]=answer
        return answer
    def batch(self,k,t,r,L):
        cid=f'{k}:{t}:{r}:sequence:L{L}'
        cap=self.capacity.loc[cid]
        p=self.parts[(self.parts.fitting_target_year==k)&(self.parts.target==t)]
        fit,early,pred=[p[p.role.eq(role)].sort_values(['sample_target_year','country_code']) for role in ('recurrent_fit','early_stop','predict')]
        labels=eligible_labels(self.data,k)
        expected=labels[(labels.target==t)&(labels.target_year>=1997)&labels.observed_target.notna()]
        require(set(fit.sample_id)==set(expected[expected.target_year.le(k-3)].index)
            and set(early.sample_id)==set(expected[expected.target_year.eq(k-2)].index),'Fitting partition differs from observed eligible outcomes')
        require(len(fit)==cap.fit_examples and len(early)==cap.early_stop_examples and len(pred)==cap.prediction_examples==10
            and fit.sample_target_year.nunique()==cap.fit_years and (fit.sample_target_year.between(1997,k-3)).all()
            and (early.sample_target_year==k-2).all() and (pred.sample_target_year==k).all()
            and (p.predictor_cutoff==p.sample_target_year-2).all(),'Incorrect chronological partition')
        require(set(pred.country_code)==set(COUNTRIES),'Missing principal prediction country')
        for frame in (fit,early,pred):
            require(frame.sample_id.is_unique and (frame.input_id==frame.country_code+':'+frame.sample_target_year.astype(str)).all()
                 and (frame.sample_id==frame.country_code+':'+t+':'+frame.sample_target_year.astype(str)).all(),'Sample identity mismatch')
        require(not(set(fit.sample_id)&set(early.sample_id) or set(fit.sample_id)&set(pred.sample_id) or set(early.sample_id)&set(pred.sample_id)),'Overlapping roles')
        if r!='annual':
            paired_r=REPS[2] if r==REPS[1] else REPS[1]
            paired_cap=self.capacity.loc[f'{k}:{t}:{paired_r}:sequence:L{L}']
            require(all(cap[x]==paired_cap[x] for x in ('status','fit_examples','fit_years','early_stop_examples','prediction_examples','retained_features')),
                    'Paired configuration feasibility differs')
        if cap.status!='input_feasible': return None,pred,str(cap.reason)
        if len(fit)<10 or fit.sample_target_year.nunique()<2 or early.empty:
            return None,pred,'insufficient_sequence_fitting_capacity'
        X,M,D,pos,definition=self.sequence(r,L)
        s=self.screen[self.screen.configuration_id.eq(cid)].sort_values('candidate_index')
        frozen=self.screen[self.screen.configuration_id.eq(f'2008:{t}:{r}:sequence:L{L}')].sort_values('candidate_index')
        require(s.feature_id.tolist()==frozen.feature_id.tolist()==definition.feature_id.tolist()
                and s.retained.dtype==bool and s.retained.tolist()==frozen.retained.tolist() and s.screening_origin.eq(2008).all(),
                'Principal registry differs from frozen 2008 registry')
        keep=np.flatnonzero(s.retained.to_numpy()); names=s.loc[s.retained,'feature_id'].tolist()
        require(len(keep)==cap.retained_features>0,'Incorrect retained feature count')
        if r!='annual':
            other=REPS[2] if r==REPS[1] else REPS[1]
            a,b,dates,positions,defn=self.sequence(other,L)
            require(pos==positions and definition.feature_id.tolist()==defn.feature_id.tolist()
                and np.array_equal(M,b) and np.array_equal(D,dates) and np.array_equal(np.isnan(X),np.isnan(a)),'CF/LI sequence alignment failure')
            oscreen=self.screen[self.screen.configuration_id.eq(f'{k}:{t}:{other}:sequence:L{L}')].sort_values('candidate_index')
            require(oscreen.feature_id.tolist()==s.feature_id.tolist() and oscreen.retained.tolist()==s.retained.tolist(),'Paired feature registry changed')
        def fetch(frame):
            ix=[pos[key] for key in frame.input_id]
            return X[ix][...,keep],M[ix],D[ix]
        f,fm,_=fetch(fit); e,em,_=fetch(early); q,qm,qd=fetch(pred)
        pp=self.pp[self.pp.configuration_id.eq(cid)].set_index('feature_id')
        require(set(pp.index)==set(names),'Preprocessing channel mismatch'); pp=pp.loc[names].reset_index()
        estimated=fit_recurrent(f,fm,definition.protected_country_encoding.to_numpy()[keep])
        np.testing.assert_allclose(pp[['median','mean','scale']].to_numpy(float),np.array([v[:3] for v in estimated]),rtol=1e-12,atol=1e-12)
        require(pp.method.tolist()==[v[3] for v in estimated] and pp.observed_fitting_positions.tolist()==[v[4] for v in estimated]
                and pp.valid_fitting_positions.tolist()==[v[5] for v in estimated],'Design preprocessing counts/method mismatch')
        ft,et,qt=[transform(a,m,estimated).astype(np.float32) for a,m in ((f,fm),(e,em),(q,qm))]
        changed=f.copy(); changed[~fm]=1e12; np.testing.assert_array_equal(ft,transform(changed,fm,estimated).astype(np.float32))
        y=labels.loc[fit.sample_id,'observed_target'].to_numpy(float); ey=labels.loc[early.sample_id,'observed_target'].to_numpy(float)
        require(np.isfinite(y).all() and np.isfinite(ey).all() and np.isfinite(y.astype(np.float32)).all() and np.isfinite(ey.astype(np.float32)).all(),'Invalid fitting labels')
        return dict(fit=fit,early=early,pred=pred,X=ft,M=fm,E=et,EM=em,P=qt,PM=qm,y=y,ey=ey,names=names,preprocessing=pp,cid=cid,pred_dates=qd),pred,''

def flatten(values, mask):
    require(values.ndim==3 and values.shape[:2]==mask.shape and mask.dtype==bool,
            'Invalid sequence/mask shape.')
    require(mask.any(axis=1).all() and not ((~mask[:,:-1]) & mask[:,1:]).any(),
            'Invalid right-padding mask.')
    clean=np.where(mask[...,None],values,0).astype(np.float32)
    require(np.isfinite(clean).all(),'Nonfinite flattened input.')
    return np.concatenate((clean.reshape(len(clean),-1),mask.astype(np.float32)),axis=1)

def flat_names(names,steps):
    return [f'timestep_{i:03d}__{name}' for i in range(steps) for name in names]+[
        f'valid_timestep_{i:03d}' for i in range(steps)]

def history(s,k):
    # Only the reference-year-permitted prefix can inform a forecast.
    prefix=s.loc[s.index<=k-2]
    observed=prefix.dropna()
    if observed.empty: return observed,observed,None,None
    j=int(observed.index[-1]); start=j
    # Find the latest uninterrupted annual block; do not join across a missing year.
    while start-1 in prefix.index and pd.notna(prefix.loc[start-1]): start-=1
    segment=prefix.loc[start:j]
    require(segment.notna().all() and list(segment.index)==list(range(start,j+1)),'Nonconsecutive estimation segment.')
    return observed,segment,j,k-j
