"""Historical execution only. Never train/fine-tune a model or fall back to archive."""
from __future__ import annotations
import gc, json, os, sys
from importlib import metadata
from pathlib import Path
import numpy as np
import pandas as pd
from .evidence import require, read, RTOL, ATOL, sha
from .scientific import REPS, LEARNED, KEY
from .fitted_inputs import InputRegistry, flatten, flat_names, history
from .validation import checked_forecasts, verify_ridge

VERSIONS={'numpy':'2.4.6','pandas':'3.0.3','tensorflow':'2.21.0','keras':'3.14.1','xgboost':'3.2.0','statsmodels':'0.14.6','scikit-learn':'1.9.0'}
INPUTS={
 'wdi.csv':'data/raw/wdi/api_snapshot/asean10_wdi_annual_1990_2024.csv',
 'annual_targets.csv':'data/processed/annual/annual_targets.csv',
 **{n:'data/processed/experimental_design/'+n for n in ('chronological_partitions.csv','configuration_capacity.csv','feature_screening.csv','recurrent_preprocessing.csv')},
 **{n:'data/processed/features/'+n for n in ('feature_registry.csv','sequence_index.csv',*(f'{r}_sequences.npz' for r in REPS))}
}
class BoundInputPaths:
    """Map Notebook 16's logical input filenames directly to authenticated originals."""
    def __init__(self,paths):self.paths=paths
    def __truediv__(self,name):return self.paths[name]

def configure_cpu():
    require(
        'tensorflow' not in sys.modules
        and 'keras' not in sys.modules,
        'Restart kernel before starting CPU historical inference'
    )

    for p, v in VERSIONS.items():
        require(
            metadata.version(p) == v,
            f'Established environment required: {p}=={v}'
        )

    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    os.environ['TF_DETERMINISTIC_OPS'] = '1'
    os.environ['KERAS_BACKEND'] = 'tensorflow'
    os.environ['TF_NUM_INTRAOP_THREADS'] = '2'
    os.environ['TF_NUM_INTEROP_THREADS'] = '1'
    import tensorflow as tf
    import keras
    import xgboost as xgb

    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from .attention import MaskedAdditiveAttention

    # Explicitly register the original custom layer.
    registered_name = 'FYP2>MaskedAdditiveAttention'

    keras.saving.get_custom_objects()[registered_name] = (
        MaskedAdditiveAttention
    )

    require(
        keras.saving.get_registered_object(registered_name)
        is MaskedAdditiveAttention,
        'Custom attention registration failed'
    )

    require(
        not tf.config.list_physical_devices('GPU'),
        'CPU-only reproduction required'
    )

    keras.mixed_precision.set_global_policy('float32')
    keras.utils.set_random_seed(42)

    return keras, xgb, SARIMAX

def ridge_predict(row,xgb,other):
    """Apply saved Ridge coefficients to newly computed constituent predictions."""
    require(row.scale_xgboost>0 and row.scale_constituent>0,'Invalid meta-input scale')
    return float(row.intercept+row.coefficient_xgboost*(xgb-row.mean_xgboost)/row.scale_xgboost+
                row.coefficient_constituent*(other-row.mean_constituent)/row.scale_constituent)

def check_prediction(y,expected):
    require(np.isfinite(y),'Nonfinite reproduced prediction')
    np.testing.assert_allclose(y,expected,rtol=RTOL,atol=ATOL)

class HistoricalEngine:
    def __init__(self,evidence):
        require(evidence.archive is None,'Live inference requires local model and input artefacts')
        self.e=evidence
        self.keras,self.xgb,self.SARIMAX=configure_cpu()
        self.f,self.idx,self.fixed,_=checked_forecasts(evidence)
        self.rc=verify_ridge(evidence,self.f)
        self.findex=self.f.set_index(['model_id','sample_id'],verify_integrity=True)
        self.models=self.idx.set_index('model_id',verify_integrity=True,drop=False)
        self.candidates=evidence.table('principal_forecasts','arima_candidate_estimates.csv')
        self.paths={n:evidence.bound_path(rel,evidence.pm['upstream_files'][rel]) for n,rel in INPUTS.items()}
        self.reg=InputRegistry(BoundInputPaths(self.paths))
        self.raw=read(self.paths['wdi.csv'])
        self.ridge_rows=self.rc.set_index(['fit_id','sample_id'],verify_integrity=True,drop=False)
        self._used_artifacts={}
        self._results={}

    def _lookup(self,model_id,sid):
        return self.findex.loc[(model_id,sid)]

    def _artifact(self,row,field,hashfield):
        rel=getattr(row,field); expected=getattr(row,hashfield)
        require(self.e.pm['files'][rel]==expected,'Model artifact registry mismatch')
        p=self.e.bound_path('outputs/principal_forecasts/'+rel,expected)
        self._used_artifacts[p]=expected
        return p

    def _learned(self,model_id):
        # Run the ten-country origin batch exactly as in Notebook 16.
        a=next(self.models.loc[[model_id]].itertuples(index=False))
        group='annual' if a.representation=='annual' else 'paired_weekly'
        fixed=self.fixed[(self.fixed.model==a.model)&(self.fixed.target==a.target)&(self.fixed.selection_group==group)]
        require(len(fixed)==1,'Frozen configuration not unique')
        L=int(json.loads(fixed.iloc[0].params)['lookback'])
        require(L in (2,3,5) and L==a.lookback_intervals,'Lookback mismatch')
        b,_,reason=self.reg.batch(a.target_year,a.target,a.representation,L)
        require(b is not None,'Infeasible fitted-input batch: '+str(reason))
        require(b['cid']==a.configuration_id and b['names']==json.loads(a.channel_ids) and b['X'].shape[1]==a.padded_timesteps and b['fit'].sample_id.tolist()==json.loads(a.fitting_sample_ids) and b['early'].sample_id.tolist()==json.loads(a.early_stop_sample_ids),'Fitted input identity')
        pp=read(self._artifact(a,'preprocessing_path','preprocessing_sha256'))
        pd.testing.assert_frame_equal(pp,b['preprocessing'],check_dtype=False,check_exact=True)
        path=self._artifact(a,'model_path','sha256')
        if a.model=='xgboost':
            model=self.xgb.Booster()
            model.load_model(path);model.set_param({'device':'cpu','nthread':1})
            rounds=int(a.used_rounds)
            require(0<rounds<=model.num_boosted_rounds(),'Invalid selected boosting range')
            model=model[:rounds];model.set_param({'device':'cpu','nthread':1})
            require(flat_names(b['names'],b['P'].shape[1])==json.loads(a.feature_ids),'Flattened schema mismatch')
            val=model.inplace_predict(np.ascontiguousarray(flatten(b['P'],b['PM']))).astype(float)
        else:
            from .attention import MaskedAdditiveAttention

            custom_objects = {
                'MaskedAdditiveAttention': MaskedAdditiveAttention,
                'FYP2>MaskedAdditiveAttention': MaskedAdditiveAttention,
            }

            model = self.keras.models.load_model(
                path,
                custom_objects=custom_objects,
                compile=False,
                safe_mode=True
            )
            require(b['names']==json.loads(a.feature_ids),'Recurrent schema mismatch')
            X,M=b['P'],b['PM']
            val=np.concatenate([np.asarray(model([X[i:i+32],M[i:i+32]],training=False),dtype=float) for i in range(0,len(X),32)])
            require(val.shape==(len(X),1),'Prediction shape')
            val=val[:,0]
        require(len(val)==10,'Expected ten country predictions')
        for sid,y in zip(b['pred'].sample_id,val):
            self._save(model_id,sid,float(y))
        del model,b
        if a.model!='xgboost':self.keras.backend.clear_session()
        gc.collect()

    def _baseline(self,model_id,sid):
        a=self._lookup(model_id,sid)
        s=self.raw[self.raw.country_code.eq(a.country_code)].set_index('reference_year')[a.target].sort_index()
        obs,segment,j,h=history(s,a.target_year)
        require(j is not None and j<=a.target_year-2 and h==a.target_year-j,'Statistical cutoff')
        if a.model=='naive':
            y=float(obs.iloc[-1])
        else:
            sel=self.candidates[(self.candidates.sample_id==sid)&self.candidates.selected_for_forecast.eq(True)]
            require(len(sel)==1 and sel.iloc[0].status=='valid','Selected ARIMA candidate')
            v=sel.iloc[0]
            require(int(v.estimation_start_year)==int(segment.index[0]) and int(v.estimation_end_year)==j,'ARIMA history mismatch')
            z=pd.Series(segment.to_numpy(float),index=pd.period_range(str(int(segment.index[0])),str(j),freq='Y'))
            mod=self.SARIMAX(z,order=(int(v.p),int(v.d),int(v.q)),seasonal_order=(0,0,0,0),trend=v.trend,simple_differencing=False,enforce_stationarity=True,enforce_invertibility=True,concentrate_scale=False)
            params=json.loads(v.parameters_json)
            require(set(params)==set(mod.param_names),'ARIMA parameter registry')
            fit=mod.filter([params[n] for n in mod.param_names],transformed=True)
            # Preserve the original calendar-year forecast horizon.
            horizon = int(h)
            require(
                horizon == h
                and horizon == int(a.target_year) - int(j)
                and horizon >= 2,
                'Invalid ARIMA forecast horizon'
            )

            pred = fit.get_forecast(
                steps=horizon
            ).predicted_mean

            require(
                len(pred) == horizon
                and pred.index[-1].year == int(a.target_year),
                'ARIMA forecast calendar mismatch'
            )

            y = float(pred.iloc[-1])
        self._save(model_id,sid,y)

    def _save(self,model_id,sid,y):
        a=self._lookup(model_id,sid)
        check_prediction(y,a.prediction)
        self._results[(model_id,sid)]=float(y)

    def reproduce(self,model_id,sid):
        """Generate a live result, or reuse a result generated in this engine session."""
        key=(model_id,sid)
        if key in self._results:return self._results[key]
        a=self._lookup(model_id,sid)
        if a.model in LEARNED:self._learned(model_id)
        elif a.model in ('naive','arima'):self._baseline(model_id,sid)
        elif a.model.startswith('xgboost+'):
            row=self.ridge_rows.loc[key]
            # Both constituent predictions come from actual current-session execution.
            x=self.reproduce(row.xgboost_model_id,sid)
            z=self.reproduce(row.constituent_model_id,sid)
            self._save(model_id,sid,ridge_predict(row,x,z))
        else:raise ValueError('Unsupported forecasting system')
        return self._results[key]

    def reproduce_all(self):
        # Run base models before ensembles. Clear registry between representation blocks.
        for a in self.f[self.f.model.isin(('naive','arima'))].itertuples(index=False):
            self.reproduce(a.model_id,a.sample_id)
        print('Reproduced statistical forecasts: 600/600',flush=True)
        n=0
        for rep in REPS:
            for a in self.idx[self.idx.representation.eq(rep)].itertuples(index=False):
                self._learned(a.model_id);n+=1
                if n%30==0:print(f'Learned fitted batches: {n}/270',flush=True)
            self.reg.seq.clear();gc.collect()
        for a in self.f[self.f.model.str.startswith('xgboost+')].itertuples(index=False):
            self.reproduce(a.model_id,a.sample_id)
        require(len(self._results)==6000,'Incomplete live reproduction')
        rows=[]
        for a in self.f.itertuples(index=False):
            y=self._results[a.model_id,a.sample_id]
            rows.append(dict(sample_id=a.sample_id,country_code=a.country_code,target=a.target,target_year=a.target_year,nominal_origin_year=a.nominal_origin_year,max_reference_year=a.max_reference_year,model=a.model,representation=a.representation,model_id=a.model_id,archived_prediction=a.prediction,reproduced_prediction=y,absolute_difference_pp=abs(y-a.prediction),within_tolerance=True))
        # Verify every source used was unchanged during execution.
        for name,p in self.paths.items():require(sha(p)==self.e.pm['upstream_files'][INPUTS[name]],'Input changed: '+name)
        for p,h in self._used_artifacts.items():require(sha(p)==h,'Fitted artefact changed: '+str(p))
        return pd.DataFrame(rows)
