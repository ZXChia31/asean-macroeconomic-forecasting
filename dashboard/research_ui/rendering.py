"""Screen/export separation. Cache exact chart arguments, not widget IDs."""
from collections import OrderedDict
from hashlib import sha256
import io
import pickle
from threading import RLock
import matplotlib.pyplot as plt
from . import charts

# Matplotlib is not globally thread-safe; serialise figure creation and saving,
# including deferred downloads executed on a different thread by Streamlit.
_LOCK=RLock()
MAX_SCREEN_BYTES=12*1024*1024
MAX_SCREEN_ENTRIES=40

def _render(factory,args,kwargs,format):
    with _LOCK:
        fig=factory(*args,**kwargs)
        try:
            if format=='png':return charts.png(fig)
            if format=='pdf':return charts.pdf(fig)
            if format!='screen':raise ValueError('Invalid export format')
            b=io.BytesIO()
            fig.savefig(b,format='png',dpi=130,bbox_inches='tight',facecolor='white')
            return b.getvalue()
        finally:plt.close(fig)

def screen_chart(state,factory,args,kwargs):
    # Pickle only trusted in-process objects for hashing; never unpickle input.
    digest=sha256(pickle.dumps((factory.__name__,args,kwargs),protocol=5)).hexdigest()
    cache=state.setdefault('_screen_chart_cache',OrderedDict())
    if digest in cache:
        cache.move_to_end(digest);return cache[digest]
    data=_render(factory,args,kwargs,'screen')
    if len(data)<=MAX_SCREEN_BYTES:
        cache[digest]=data
        while len(cache)>MAX_SCREEN_ENTRIES or sum(map(len,cache.values()))>MAX_SCREEN_BYTES:
            cache.popitem(last=False)
    return data

def export_chart(factory,args,kwargs,format):
    return _render(factory,args,kwargs,format)
