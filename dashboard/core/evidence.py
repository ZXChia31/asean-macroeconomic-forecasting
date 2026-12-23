"""Read-only access to the published research results.

The checksums below identify the one set of results that the dashboard may display.
"""
from __future__ import annotations
import hashlib, io, json, zipfile, csv
from pathlib import Path
import pandas as pd

PINS={
 'principal_forecasts':'7cd6e0ccfb9b155942f13a1b9358a7fae7fed4afaa7dbd3ed729e6e538ed49e0',
 'principal_evaluation':'55136172b662bf328fa9fb09f53c613ee308ea1851027c62d78d23cd3a4d8168',
 'imf_benchmarking':'59bec513e6dc612d88aeca72c2e3f903d3e2fbc1ebde4ea8238308ab14f28c93',
 'explainability':'451f1b7654bbbda8d2687b438c3e3fcf58d494332397aaf3f905678eb46f3ddb',
 'explainability_classic':'07229510ea28f1398bf3b06636d21c1d5cb8891218238a3b6ca851aa8328922f',
 'explainability_comprehensive':'b588ba6185e910206994d5467e934d6aa162ecfa61e67d1722d7a93b5b87e43b',
 'temporal_reconstruction_diagnostic':'6f3e4975fc0f2a76115c721126b8586ae91a286c386bd4d36a09316e9c9aa5c1',
 'thesis_figures/temporal_representation':'4323d72391d007a54e8a9eb26d4f79c02d33dfb49fcf577cd68927aa6b6484aa',
}
RUN='a36716cd2d692164b9ade43da645c78f667d92354773546ae0445a2799adaee2'
EVAL='aa1aa3dbd8b8ee5ba49d8b9e4cd39011d51b5e0970987f4d61616bd79c113cbd'
DIAG='d2021f87db9d864a74e753c71a0e8f5499cde0c3fa0846ad907bd98fe8cb9de0'
BENCH='a6ab1bc941108ab43fec6933299ffb87ae1b94934131b8e16760273b54bb5efa'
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
