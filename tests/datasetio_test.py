"""python tests/datasetio_test.py"""
import os,sys,tempfile,io; os.environ['AIRS_DATA']=tempfile.mkdtemp(); os.environ['ELIZA_TESTING']='1'; sys.path.insert(0,os.path.join(os.path.dirname(__file__),'..'))
import numpy as np
from fastapi.testclient import TestClient
from backend.app import app
from backend import engine as E
c=TestClient(app); ds=c.post('/api/datasets/demo/nlp').json()['id']
x=c.get(f'/api/datasets/{ds}/export'); assert x.status_code==200 and 'eliza-dataset.npz' in x.headers['content-disposition']
r=c.post('/api/datasets/import',files={'file':('d.npz',x.content)}).json(); assert r['id']==ds and r['deduplicated']          # same content: reused
os.remove(E._npz(ds)); E._idx_write({}); r=c.post('/api/datasets/import',files={'file':('d.npz',x.content)}).json()           # fresh workspace
assert not r['deduplicated'] and E.load_ds(r['id'])['hash']==E.dhash(*[E.load_ds(r['id'])[k] for k in ('X','y')])
with np.load(io.BytesIO(x.content),allow_pickle=False) as z: a={k:z[k] for k in z.files}
a['x']=a['x'].copy(); a['x'][0]^=1; b=io.BytesIO(); np.savez(b,**a)                                                          # edited content
t=c.post('/api/datasets/import',files={'file':('d.npz',b.getvalue())}); assert t.status_code==400 and 'fingerprint' in t.text
b=io.BytesIO(); np.savez(b,obj=np.array([{'a':1}],dtype=object),allow_pickle=True); assert c.post('/api/datasets/import',files={'file':('d.npz',b.getvalue())}).status_code==400   # pickled arrays refused
assert c.post('/api/datasets/import',files={'file':('d.npz',b'junk')}).status_code==400 and c.get('/api/datasets/zzzzzzzz/export').status_code==404
print("DATASETIO TEST PASSED")
