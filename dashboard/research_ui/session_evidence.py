"""Version-aware session cache. No globally shared mutable evidence objects."""
from pathlib import Path
from .data import ResearchData

def session_evidence(state):
    settings=ResearchData.settings()
    previous=state.get('_verified_evidence')
    if previous and previous[0]==settings:
        try:
            if previous[1].signature()==previous[2]:return previous[1]
        except OSError:
            pass
    # Fail closed: discard stale evidence and chart bytes before validation.
    state.pop('_verified_evidence',None)
    state.pop('_screen_chart_cache',None)
    state.pop('_live_result',None)
    d=ResearchData(*settings)
    state['_verified_evidence']=(settings,d,d.verified_signature)
    return d
