"""python tests/eda_test.py"""
import os,sys,tempfile,io,zipfile; os.environ['AIRS_DATA']=tempfile.mkdtemp(); os.environ['ELIZA_TESTING']='1'; sys.path.insert(0,os.path.join(os.path.dirname(__file__),'..'))
import numpy as np; from PIL import Image
from fastapi.testclient import TestClient
from backend.app import app
from backend import engine as E
c=TestClient(app)
d=c.post('/api/datasets/demo/nlp').json()['id']; r=c.get(f'/api/datasets/{d}/eda').json(); assert r['domain']=='nlp' and len(r['histogram'])==10 and r['top_words'] and r['samples'] and r['vocabulary']>10
rows="a,b,c,label\n"+"\n".join(f"{i%2},{(i%2)*2},1,{'yes' if i%2 else 'no'}" for i in range(80)); t=E.build_ds("tabular","tab","train","t.csv",rows.encode())["id"]
r=c.get(f'/api/datasets/{t}/eda').json(); txt=" ".join(f['text'] for f in r['findings']); assert 'constant' in txt and 'leakage' in txt and r['correlated_pairs'] and r['label_correlation'][0]['column'] in ('a','b')
z=io.BytesIO()
with zipfile.ZipFile(z,'w') as f:
    for k in range(12):
        for cl,v in (('dark',10),('light',200)):
            b=io.BytesIO(); Image.fromarray(np.full((24,24,3),v+k,np.uint8)).save(b,'PNG'); f.writestr(f'{cl}/{k}.png',b.getvalue())
v=E.build_ds("cv","img","train","i.zip",z.getvalue())["id"]; r=c.get(f'/api/datasets/{v}/eda').json(); txt=" ".join(f['text'] for f in r['findings'])
assert len(r['thumbnails'])==8 and r['thumbnails'][0]['src'].startswith('data:image/png') and 'brightness' in txt and 'uniform' in txt and 'smaller than 32' in txt
assert c.get('/api/datasets/zzzzzzzz/eda').status_code==404
print("EDA TEST PASSED")
