"""Publish only fully verified, newly executed historical reproduction results."""
from datetime import datetime, timezone
from importlib import metadata
import hashlib, json, os, shutil, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from .evidence import PINS,RUN,EVAL,DIAG,BENCH,RTOL,ATOL,require,sha,read
from .historical_inference import VERSIONS
KEYS=['sample_id','country_code','target','target_year','nominal_origin_year','max_reference_year','model','representation','model_id']
FILES=('historical_reproduction.csv',)

def validate_reproduction(e,frame):
    f=e.table('principal_forecasts','principal_forecasts.csv')
    require(len(frame)==6000 and not frame.duplicated(KEYS).any(),'Live forecast coverage')
    j=f[KEYS+['prediction']].merge(frame,on=KEYS,validate='one_to_one')
    require(len(j)==6000,'Live forecast identity')
    np.testing.assert_array_equal(j.prediction,j.archived_prediction)
    require(np.isfinite(j.reproduced_prediction).all() and j.within_tolerance.eq(True).all(),'Live forecast validity')
    np.testing.assert_allclose(j.reproduced_prediction,j.prediction,rtol=RTOL,atol=ATOL)
    np.testing.assert_allclose(j.absolute_difference_pp,(j.reproduced_prediction-j.prediction).abs(),rtol=0,atol=0)
    return j

def read_publication(root,e):
    out=Path(root)/'outputs/dashboard_preparation'
    m=json.loads((out/'data_provenance.json').read_text(encoding='utf-8'))
    require(m['schema']=='FYP2_DASHBOARD_PREPARATION' and m['principal_run_id']==RUN and m['evaluation_id']==EVAL and m['source_manifests']==PINS and m['live_reproduction_performed'] is True and m['forecast_models_retrained'] is False,'Dashboard publication identity')
    require(m['tolerance']=={'rtol':RTOL,'atol':ATOL} and m['rows']=={'historical_reproduction.csv':6000},'Publication protocol')
    require({p.name for p in out.iterdir() if p.is_file()}==set(FILES)|{'data_provenance.json'},'Publication inventory')
    require(sha(out/FILES[0])==m['files'][FILES[0]],'Dashboard reproduction checksum')
    for name,digest in m['implementation_files'].items():
        if name.endswith('.py'):
            require(sha(Path(root)/name)==digest,'Implementation changed: '+name)
    t=read(out/FILES[0]);validate_reproduction(e,t)
    return m,t

def publish(root,e,frame,audit,notebook):
    root=Path(root).resolve()
    out=root/'outputs/dashboard_preparation'
    require(not out.exists(),'Existing dashboard preparation publication; preserve it')
    validate_reproduction(e,frame)
    for pub,h in PINS.items():
        require(sha(root/'outputs'/pub/'data_provenance.json')==h,'Research manifest changed')
    code={p.relative_to(root).as_posix():sha(p) for p in sorted((root/'dashboard/core').glob('*.py'))}
    code['dashboard/__init__.py']=sha(root/'dashboard/__init__.py')
    code[Path(notebook).resolve().relative_to(root).as_posix()]=sha(notebook)
    lock=out.parent/'.dashboard_preparation_publish.lock'
    # Exclusive publication lock; never remove someone else's lock.
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    os.close(fd)
    stage=None
    try:
        require(not out.exists(),'Concurrent publication exists')
        stage=Path(tempfile.mkdtemp(prefix='.dashboard_preparation_',dir=out.parent))
        path=stage/FILES[0]
        frame.to_csv(path,index=False,na_rep='',float_format='%.17g',lineterminator='\n')
        r=read(path);validate_reproduction(e,r)
        for c in frame.columns:
            if pd.api.types.is_numeric_dtype(frame[c]):
                np.testing.assert_array_equal(frame[c].to_numpy(),r[c].to_numpy())
            else: require(frame[c].astype(str).eq(r[c].astype(str)).all(),'CSV round trip '+c)
        per=frame.groupby('model').absolute_difference_pp.agg(['count','max']).reset_index()
        m=dict(schema='FYP2_DASHBOARD_PREPARATION',principal_run_id=RUN,evaluation_id=EVAL,diagnostic_id=DIAG,benchmark_id=BENCH,
            source_manifests=PINS,implementation_files=code,created_utc=datetime.now(timezone.utc).isoformat(),
            packages={p:metadata.version(p) for p in VERSIONS},tolerance={'rtol':RTOL,'atol':ATOL},
            live_reproduction_performed=True,execution_device='CPU',forecast_models_retrained=False,
            principal_forecasts_modified=False,principal_model_reselection=False,
            application_functionality_verified=False,public_deployment_verified=False,
            historical_publication_availability_verified=False,archive_audit=audit,
            max_absolute_difference_pp=float(frame.absolute_difference_pp.max()),
            reproduction_by_model=per.to_dict('records'),rows={FILES[0]:len(frame)},files={FILES[0]:sha(path)})
        (stage/'data_provenance.json').write_text(json.dumps(m,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        require(not out.exists(),'Concurrent publication')
        stage.rename(out)
    finally:
        if stage and stage.exists():shutil.rmtree(stage)
        lock.unlink()
    return read_publication(root,e)
