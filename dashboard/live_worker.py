"""Isolated CPU process using Notebook 17's unchanged, verified local core."""
import json,sys
from pathlib import Path

def main():
    if len(sys.argv)!=4:raise SystemExit('Usage: live_worker.py ROOT MODEL_ID SAMPLE_ID')
    root=Path(sys.argv[1]).resolve()
    sys.path.insert(0,str(root))
    # The archive layer checks the code digest before importing original core.
    from research_ui.data import ResearchData
    d=ResearchData(root)
    if d.live_reason:raise RuntimeError(d.live_reason)
    from dashboard.core.evidence import Evidence, require, sha
    from dashboard.core.preparation import read_publication
    from dashboard.core.historical_inference import HistoricalEngine, INPUTS
    with Evidence(root) as e:
        m,_=read_publication(root,e)
        engine=HistoricalEngine(e)
        mid,sid=sys.argv[2:]
        y=engine.reproduce(mid,sid)
        for name,p in engine.paths.items():require(sha(p)==e.pm['upstream_files'][INPUTS[name]],'Input changed: '+name)
        for p,h in engine._used_artifacts.items():require(sha(p)==h,'Fitted artefact changed')
        read_publication(root,e)
        a=engine._lookup(mid,sid)
        print('FYP2_RESULT='+json.dumps(dict(model_id=mid,sample_id=sid,prediction=float(y),archived_prediction=float(a.prediction),absolute_difference_pp=abs(float(y)-float(a.prediction)),execution='new_cpu_historical_reproduction'),allow_nan=False),flush=True)
if __name__=='__main__':main()
