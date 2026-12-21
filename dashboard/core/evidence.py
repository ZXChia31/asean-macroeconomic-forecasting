"""Read-only access to the accepted FYP2 publications, on disk or in evidence ZIP."""
from __future__ import annotations
import hashlib, io, json, zipfile, csv
from pathlib import Path
import pandas as pd

PINS={
 'principal_forecasts':'802381abf2888d307ac2ba72674f207ac755c4b78a2354b483b111bb06ac7d54',
 'principal_evaluation':'5ecba49e4c26fd8060bd3de485686785ac3c5f85c15fe614a6a98809a3c7d0d8',
 'imf_benchmarking':'b4cf9a1ce256e468337cf303f09f4c13bd26ac176fa2b0efbdbe2070d330a7f8',
 'explainability':'72ec571812d634928861d2acd6d2fc635ba534cc506a9e2fcad1d0a944ecc61d',
 'explainability_classic':'958b025ed04d79786776d878ae025ca739d63cfb84401f40b9bdda3f1cedbc63',
 'explainability_comprehensive':'e9bbc7377e7e47cd497f1bc33a8d53d869e6a1103bf966c442ae10ba8f7d8b12',
 'temporal_reconstruction_diagnostic':'aed11eaed4589f106126c55e498c4a5ec96ae533489f372aac8c04c2f7e5baa6',
 'thesis_figures/temporal_representation':'d9e5cbc51f7c6c7b77d63bde797f9f17f919b630ef57a08cb7bf6defcae39841',
}
RUN='944395d5da85a8021765e8e67e7f7ee3364b8db6896f02d329398ec0ba963657'
EVAL='4c82a08cddbb5e2efcf5269396f6debf37e5d7b227ced006263cb0ef32e234aa'
DIAG='d5e73dc2bdcd772c229ec5508484a41574bef9a3dfc93256213b93f4bd0ea552'
BENCH='644af04869c9248383e8426155e5595a9e2eb4986f5351f26a1d51a743ffdc0b'
RTOL,ATOL=1e-5,1e-6

def require(ok,message):
    if not bool(ok): raise ValueError(message)

def sha(p):
    with Path(p).open('rb') as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()

def sha_bytes(b):return hashlib.sha256(b).hexdigest()

def safe(base,rel):
    p=Path(rel)
    require(not p.is_absolute() and '..' not in p.parts and '\\' not in str(rel) and ':' not in str(rel),'Unsafe path: '+str(rel))
    q=(Path(base)/p).resolve()
    require(q.is_relative_to(Path(base).resolve()),'Path escape')
    return q

def read(p,**kw):
    return pd.read_csv(p,keep_default_na=False,na_values=[''],float_precision='round_trip',**kw)

class Evidence:
    def __init__(self,source):
        self.source=Path(source).resolve()
        self.archive=zipfile.ZipFile(self.source) if self.source.is_file() else None
        if self.archive:
            names=self.archive.namelist()
            require(len(names)==len(set(names)),'Duplicate archive entries')
        self.manifests={}
        try:
            for pub,pin in PINS.items():
                b=self._bytes(f'outputs/{pub}/data_provenance.json')
                require(sha_bytes(b)==pin,'Manifest mismatch: '+pub)
                self.manifests[pub]=json.loads(b)
            self.pm=self.manifests['principal_forecasts']
            em=self.manifests['principal_evaluation']; im=self.manifests['imf_benchmarking']; dm=self.manifests['temporal_reconstruction_diagnostic']
            require(self.pm['run_id']==RUN and em['evaluation_id']==EVAL and im['benchmark_id']==BENCH and dm['diagnostic_id']==DIAG,'Run identity mismatch')
            require(em['principal_manifest_sha256']==PINS['principal_forecasts'] and im['inputs']['outputs/temporal_reconstruction_diagnostic/data_provenance.json']==PINS['temporal_reconstruction_diagnostic'],'Publication lineage')
            s=self.manifests['thesis_figures/temporal_representation']['inputs']
            require(s['evaluation_manifest_sha256']==PINS['principal_evaluation'] and s['diagnostic_manifest_sha256']==PINS['temporal_reconstruction_diagnostic'],'Supplement lineage')
        except BaseException:
            self.close();raise

    def _bytes(self,rel):
        if self.archive:return self.archive.read(rel)
        return safe(self.source,rel).read_bytes()

    def file(self,pub,name):
        m=self.manifests[pub]
        require(name in m['files'],'Not bound by manifest: '+name)
        b=self._bytes(f'outputs/{pub}/{name}')
        require(sha_bytes(b)==m['files'][name],'Artifact checksum mismatch: '+pub+'/'+name)
        return b

    def table(self,pub,name,**kw):
        m=self.manifests[pub]
        require(name in m.get('rows',{}),'Not a declared table: '+name)
        t=read(io.BytesIO(self.file(pub,name)),**kw)
        require(len(t)==m['rows'][name],'Table row count mismatch: '+name)
        return t

    def figure(self,pub,name):
        require(Path(name).suffix.lower() in {'.png','.pdf','.svg'},'Not a figure')
        return self.file(pub,name)

    def bound_path(self,rel,expected):
        require(self.archive is None,'Live inference requires original project root, not exported ZIP')
        p=safe(self.source,rel)
        require(p.is_file() and sha(p)==expected,'Missing or modified local input: '+rel)
        return p

    def verify_display_inventory(self):
        rows=[]
        for pub,m in self.manifests.items():
            for name,h in m['files'].items():
                kind='table' if name in m.get('rows',{}) else 'figure' if Path(name).suffix.lower() in {'.png','.pdf','.svg'} else 'caption' if Path(name).suffix.lower() in {'.md','.txt'} else None
                if kind is None:continue
                b=self.file(pub,name)
                if kind=='table':
                    csv.field_size_limit(64*1024*1024)
                    reader=csv.reader(io.TextIOWrapper(io.BytesIO(b),encoding='utf-8-sig',newline=''))
                    require(bool(next(reader,None)) and sum(1 for _ in reader)==m['rows'][name],'CSV row count mismatch: '+name)
                rows.append(dict(publication=pub,path=f'outputs/{pub}/{name}',kind=kind,sha256=h,bytes=len(b)))
        return pd.DataFrame(rows)

    def close(self):
        if self.archive:self.archive.close()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
