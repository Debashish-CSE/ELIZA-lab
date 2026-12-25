"""python tests/notebook_import_test.py"""
import os,sys,json,tempfile; os.environ['AIRS_DATA']=tempfile.mkdtemp(); os.environ['ELIZA_TESTING']='1'; sys.path.insert(0,os.path.join(os.path.dirname(__file__),'..'))
from fastapi.testclient import TestClient
from backend.app import app
c=TestClient(app)
cell=lambda n,s,o=[]:{"cell_type":"code","execution_count":n,"source":s,"outputs":o}
nb={"nbformat":4,"cells":[cell(2,["!pip install x\n","import pandas as pd\n","lr = 2e-5\n","df = pd.read_csv('a.csv')"]),
  cell(1,"m = LogisticRegression(C=10)",[{"output_type":"stream","text":"val_accuracy: 0.91  loss=0.2"},{"output_type":"error","ename":"ValueError","evalue":"bad"}])]}
r=c.post('/api/notebooks',files={'file':('t.ipynb',json.dumps(nb).encode())}).json()
assert {p['name'] for p in r['params']}=={'lr','C'} and [m['value'] for m in r['metrics']]==[0.91,0.2]
assert r['datasets'] and r['models'] and r['errors'] and r['libraries']==['pandas'] and any('out of order' in w for w in r['warnings'])
assert len(c.get('/api/notebooks?q=c=10').json())==1 and not c.get('/api/notebooks?q=zzz').json()
assert c.get(f"/api/notebooks/{r['id']}/original").json()==nb
assert c.post('/api/notebooks',files={'file':('x.ipynb',b'nope')}).status_code==400
assert c.post('/api/run',json={"domain":"nlp","train_id":"../../x"}).status_code==400
assert c.delete(f"/api/notebooks/{r['id']}").status_code==200 and not c.get('/api/notebooks').json()
p=c.post('/api/projects',json={"name":"P"}).json(); assert c.get('/api/projects').json()[0]['id']==p['id']
csv=os.path.join(os.environ['AIRS_DATA'],'d.csv'); open(csv,'w').write("text,label\n"+"\n".join(f"word{i} here,{i%2}" for i in range(40)))
d=c.post('/api/folders/import',json={"path":csv,"domain":"nlp"}).json(); assert d['kind']=='dataset'
r=c.get(f"/api/recommend/{d['id']}").json(); assert r['spec']['protocol']['type']=='kfold' and r['why']
assert c.get('/api/recommend/'+d['id']+'?model=tf_nlp').json()['spec']['model']['params']['max_length']==64
r['spec']['features'][0]['params']['min_df']=1
rid=c.post('/api/run',json={**r['spec'],"domain":"nlp","train_id":d['id'],"project":p['id']}).json()['run_id']
import time
while c.get(f'/api/runs/{rid}').json()['status'] in ('queued','running'): time.sleep(.2)
assert c.get(f'/api/runs/{rid}').json()['status']=='done'
print("NOTEBOOK IMPORT TEST PASSED")
