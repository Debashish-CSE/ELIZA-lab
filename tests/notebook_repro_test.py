"""python tests/notebook_repro_test.py"""
import os,sys,tempfile,json,time; os.environ['AIRS_DATA']=tempfile.mkdtemp(); os.environ['ELIZA_TESTING']='1'; sys.path.insert(0,os.path.join(os.path.dirname(__file__),'..'))
from fastapi.testclient import TestClient
from backend.app import app
c=TestClient(app)
cell=lambda n,s,o=[]:{"cell_type":"code","execution_count":n,"source":s,"outputs":o}
out=lambda t:[{"output_type":"stream","text":t}]
nb={"nbformat":4,"cells":[cell(1,"from sklearn.feature_extraction.text import TfidfVectorizer\nfrom sklearn.linear_model import LogisticRegression\ntext = df.text.str.lower()\nvec = TfidfVectorizer(ngram_range=(1,2))"),
 cell(2,"model = LogisticRegression(C=10)\nscores = cross_val_score(model, X, y, cv=5)",out("train accuracy: 0.99\ntest accuracy: 0.91\nmacro f1: 0.88\nloss: 0.31"))]}
n=c.post('/api/notebooks',files={'file':('t.ipynb',json.dumps(nb).encode())}).json()['id']
p=c.post(f'/api/notebooks/{n}/plan',json={"domain":"nlp"}).json(); names=[i['name'] for i in p['items']]
assert p['source']=='keywords' and p['spec']['model']['name']=='logreg' and p['spec']['model']['params']=={'C':10.0} and 'tfidf' in names and 'lowercase' in names and p['spec']['protocol']=={'type':'kfold','k':5}
assert all(i['verified'] for i in p['items'])                                                     # every quote really comes from the notebook
cl=c.post(f'/api/notebooks/{n}/claims',json={}).json(); v={x['key']:x['value'] for x in cl['claims']}
assert cl['source']=='recorded outputs' and v=={'accuracy':0.91,'f1':0.88} and all(x['verified'] for x in cl['claims'])    # train accuracy and loss are not claims
ds=c.post('/api/datasets/demo/nlp').json()['id']; spec={**p['spec'],"train_id":ds}
rid=c.post('/api/run',json=spec).json()['run_id']
while c.get(f'/api/runs/{rid}').json()['status'] in ('queued','running'): time.sleep(.2)
assert c.get(f'/api/runs/{rid}').json()['status']=='done'
card=c.post(f'/api/notebooks/{n}/scorecard',json={"run_id":rid,"claims":cl['claims']}).json(); assert {r['key'] for r in card['rows']}=={'accuracy','f1'} and all(r['verdict'] for r in card['rows']) and 'same dataset' in card['caveat']
assert c.post(f'/api/notebooks/{n}/plan',json={"domain":"zzz"}).status_code==400 and c.post('/api/notebooks/deadbeef/plan',json={}).status_code==404 and c.post('/api/notebooks/deadbeef/claims',json={}).status_code==404
print("NOTEBOOK REPRO TEST PASSED")
