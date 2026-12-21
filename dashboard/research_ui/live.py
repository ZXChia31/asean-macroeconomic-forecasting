import json,os,subprocess,sys
from pathlib import Path
import numpy as np
from core.evidence import require, RTOL, ATOL

def _execute_live(d,row,timeout=300):
    require(not d.live_reason,'Live inference unavailable: '+d.live_reason)
    worker=Path(__file__).resolve().parents[1]/'live_worker.py'
    env=os.environ.copy();env['PYTHONDONTWRITEBYTECODE']='1'
    result=subprocess.run([sys.executable,str(worker),str(d.root),str(row.model_id),str(row.sample_id)],cwd=d.root,env=env,capture_output=True,text=True,timeout=timeout,check=False)
    if result.returncode:
        raise RuntimeError('Historical execution failed; no archived fallback.\n'+result.stderr[-3000:])
    lines=[x[len('FYP2_RESULT='):] for x in result.stdout.splitlines() if x.startswith('FYP2_RESULT=')]
    require(len(lines)==1,'No unique live execution result')
    v=json.loads(lines[0]);require(v['model_id']==row.model_id and v['sample_id']==row.sample_id and v['execution']=='new_cpu_historical_reproduction','Live result identity')
    require(v['archived_prediction']==float(row.prediction) and np.isfinite(v['prediction']),'Live result validity')
    np.testing.assert_allclose(v['prediction'],row.prediction,rtol=RTOL,atol=ATOL)
    require(v['absolute_difference_pp']==abs(v['prediction']-row.prediction),'Live difference mismatch')
    return v


from threading import Lock

_REPRODUCTION_LOCK = Lock()

class ReproductionBusy(RuntimeError):
    pass

def run_live(d,row,timeout=300):
    if not _REPRODUCTION_LOCK.acquire(blocking=False):
        raise ReproductionBusy(
            'Another historical reproduction is running. Please try again shortly.'
        )
    try:
        return _execute_live(d,row,timeout)
    finally:
        _REPRODUCTION_LOCK.release()
