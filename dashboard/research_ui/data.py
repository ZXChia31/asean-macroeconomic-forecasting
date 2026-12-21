"""Read-only evidence boundary. No forecast training or publication writes."""
from collections import OrderedDict
import io
import json
import os
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from core.evidence import Evidence, PINS, RUN, EVAL, DIAG, BENCH, RTOL, ATOL, require, safe, sha, sha_bytes, read
from core.scientific import COUNTRIES, TARGETS, YEARS, SYSTEMS, GROUPS, LABELS, CONFIGS, TNAMES
from core.validation import checked_forecasts, audit_archived

PE = 'principal_evaluation'
PF = 'principal_forecasts'
TD = 'temporal_reconstruction_diagnostic'
IM = 'imf_benchmarking'
XC = 'explainability_comprehensive'
XA = 'explainability'
XP = 'explainability_classic'
COUNTRY_NAMES = dict(zip(COUNTRIES, ('Brunei','Cambodia','Indonesia','Lao PDR','Malaysia','Myanmar','Philippines','Singapore','Thailand','Viet Nam')))
REP = {'annual_native':'Annual-native','annual':'Annual','carry_forward':'Carry-forward','linear_interpolation':'Linear interpolation','institutional':'IMF WEO'}
GEO = ('ASEAN-10','High income','Upper middle income','Lower middle income',*COUNTRIES)
PERIODS = ('2010–2024','2010–2019','2020–2022','2023–2024')
KEYS = ['sample_id','country_code','target','target_year','nominal_origin_year','max_reference_year','model','representation','model_id']
def config_name(pair):
    m,r=pair
    return f"{LABELS.get(m,m)} | {REP[r]}"
def geo_name(g):
    return COUNTRY_NAMES.get(g,g)
def filter_rows(df, **kwargs):
    for k,v in kwargs.items():
        df=df.loc[df[k].eq(v)]
    return df.copy()
def display_configs(df):
    d=df.copy()
    if 'model' in d: d['model']=d.model.map({**LABELS,'imf_weo':'IMF WEO'}).fillna(d.model)
    if 'representation' in d: d['representation']=d.representation.map(REP).fillna(d.representation)
    return d
def select_metrics(df,target,geo,support='common'):
    scope='regional' if geo=='ASEAN-10' else 'country' if geo in COUNTRIES else 'income_group'
    stratum={'Upper middle income':'Upper-middle income','Lower middle income':'Lower-middle income'}.get(geo,geo)
    return filter_rows(df,target=target,scope=scope,stratum=stratum,support=support).sort_values('rmse_rank')
def atlas_filter(df, target, geo, period, model=None, representation=None):
    q=filter_rows(df,target=target,geography=geo,period=period)
    if model is not None: q=filter_rows(q,**({'ensemble':model} if 'ensemble' in q else {'model':model}))
    if representation is not None: q=filter_rows(q,representation=representation)
    return q

class ResearchData:
    def __init__(self,root,source=None,prep=None):
        self.root=Path(root).resolve()
        self.source=Path(source).resolve() if source else self.root
        self.prep=Path(prep).resolve() if prep else self.root/'outputs/dashboard_preparation'
        self.archive=self.source.is_file()
        self._tables=OrderedDict()
        self._cache_bytes=0
        require(self.archive or self.source==self.root,'Local source must be original project root')
        with Evidence(self.source) as e:
            self._watched=[self.source] if self.archive else [
                safe(self.root,f'outputs/{pub}/{name}')
                for pub,m in e.manifests.items()
                for name in ['data_provenance.json', *[n for n in m['files'] if n in m.get('rows',{}) or Path(n).suffix.lower() in {'.png','.pdf','.svg','.md','.txt'}]]
            ]
            self._watched += [self.prep] if self.prep.is_file() else [self.prep/'data_provenance.json',self.prep/'historical_reproduction.csv']
            initial=self.signature()
            # Thorough forecast lineage and observed-outcome verification.
            self.forecasts,self.learned_index,_,self.scored=checked_forecasts(e)
            self.manifest,self.reproduction=self._read_preparation(e)
        self.live_reason=self._live_reason()
        require(initial==self.signature(),'Evidence changed during validation; retry with stable files')
        self.verified_signature=initial
    @classmethod
    def settings(cls):
        root=Path(os.environ.get('FYP2_PROJECT_ROOT',Path(__file__).resolve().parents[2])).resolve()
        # Optional public bundle is explicit and cannot override a full local project.
        public=Path(__file__).resolve().parents[1]/'public_evidence'
        src=os.environ.get('FYP2_EVIDENCE_ZIP')
        prep=os.environ.get('FYP2_PREPARATION_ZIP')
        if not src and not prep and not (root/'outputs/principal_forecasts/data_provenance.json').is_file() and (public/'dashboard_evidence.zip').is_file():
            src,prep=public/'dashboard_evidence.zip',public/'dashboard_preparation_results.zip'
        return root,Path(src).resolve() if src else None,Path(prep).resolve() if prep else None
    @classmethod
    def from_env(cls):return cls(*cls.settings())
    def signature(self):
        # Metadata is a change detector, not a substitute for SHA-256 authentication.
        # On a change, the application constructs a new fully verified snapshot.
        out=[]
        for p in self._watched:
            s=p.stat()
            out.append((str(p),s.st_size,s.st_mtime_ns,s.st_ctime_ns,s.st_ino))
        return tuple(out)
    def table(self,pub,name):
        key=(pub,name)
        if key in self._tables:
            data,n=self._tables[key];self._tables.move_to_end(key)
            return data.copy(deep=True)
        with Evidence(self.source) as e:data=e.table(pub,name+'.csv',low_memory=False)
        n=int(data.memory_usage(index=True,deep=True).sum())
        limit=64*1024*1024
        if n<=limit:
            while self._tables and self._cache_bytes+n>limit:
                _,(_,size)=self._tables.popitem(last=False);self._cache_bytes-=size
            self._tables[key]=(data,n);self._cache_bytes+=n
            return data.copy(deep=True)
        return data
    def _read_preparation(self,e):
        names={'data_provenance.json','historical_reproduction.csv'}
        if self.prep.is_file():
            with zipfile.ZipFile(self.prep) as z:
                require(set(z.namelist())==names and len(z.namelist())==2,'Preparation archive inventory mismatch')
                manifest_bytes=z.read('data_provenance.json'); raw=z.read('historical_reproduction.csv')
        else:
            require({p.name for p in self.prep.iterdir() if p.is_file()}==names,'Preparation directory inventory mismatch')
            manifest_bytes=(self.prep/'data_provenance.json').read_bytes()
            raw=(self.prep/'historical_reproduction.csv').read_bytes()
        m=json.loads(manifest_bytes)
        require(m['schema']=='FYP2_DASHBOARD_PREPARATION' and m['principal_run_id']==RUN and m['evaluation_id']==EVAL and m['diagnostic_id']==DIAG and m['benchmark_id']==BENCH and m['source_manifests']==PINS,'Preparation lineage mismatch')
        require(m['live_reproduction_performed'] is True and m['forecast_models_retrained'] is False and m['principal_forecasts_modified'] is False and m['principal_model_reselection'] is False,'Incorrect execution declaration')
        require(m['tolerance']=={'rtol':RTOL,'atol':ATOL} and m['rows']=={'historical_reproduction.csv':6000} and sha_bytes(raw)==m['files']['historical_reproduction.csv'],'Preparation integrity mismatch')
        t=read(io.BytesIO(raw))
        require(len(t)==6000 and not t.duplicated(KEYS).any(),'Incomplete reproduction grid')
        j=self.forecasts[KEYS+['prediction']].merge(t,on=KEYS,validate='one_to_one')
        require(len(j)==6000,'Reproduction identity mismatch')
        np.testing.assert_array_equal(j.prediction,j.archived_prediction)
        require(j.within_tolerance.eq(True).all(),'Reproduction status mismatch')
        np.testing.assert_allclose(j.reproduced_prediction,j.prediction,rtol=RTOL,atol=ATOL)
        np.testing.assert_array_equal(j.absolute_difference_pp,(j.reproduced_prediction-j.prediction).abs())
        require(float(j.absolute_difference_pp.max())==m['max_absolute_difference_pp'],'Maximum difference mismatch')
        return m,t
    def _live_reason(self):
        if self.archive or self.prep.is_file():
            return 'Archive review only. Original fitted artefacts and inputs are not available through the export.'
        try:
            for rel,digest in self.manifest['implementation_files'].items():
                if rel.endswith('.py'):require(sha(safe(self.root,rel))==digest,'Original preparation code differs: '+rel)
            from importlib import metadata
            for pkg,version in self.manifest['packages'].items():
                require(metadata.version(pkg)==version,'Original environment required: '+pkg+'=='+version)
            with Evidence(self.root) as e:
                # Detect absent original upstream files without rehashing large tensors on every rerun.
                from core.historical_inference import INPUTS
                for rel in INPUTS.values():
                    require(safe(self.root,rel).is_file(),'Original upstream file absent: '+rel)
                for col in ('model_path','preprocessing_path'):
                    for rel in self.learned_index[col].unique():
                        require(safe(self.root,'outputs/principal_forecasts/'+rel).is_file(),'Original fitted file absent: '+rel)
        except Exception as exc:
            return str(exc)
        return ''
    def audit(self):
        with Evidence(self.source) as e:return audit_archived(e)
