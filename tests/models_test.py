"""python tests/models_test.py  (sequence models are skipped without PyTorch)"""
import os,sys,time,tempfile,importlib.util; os.environ['AIRS_DATA']=tempfile.mkdtemp(); os.environ['ELIZA_TESTING']='1'; sys.path.insert(0,os.path.join(os.path.dirname(__file__),'..'))
from fastapi.testclient import TestClient
from backend.app import app
c=TestClient(app); ds=c.post('/api/datasets/demo/nlp').json()['id']
names=["bagging","adaboost","extra_trees","voting","stacking","blending"]+(["lstm","bilstm","cnn_bilstm"] if importlib.util.find_spec('torch') else [])
for m in names:
    f="token_ids" if "lstm" in m else "tfidf"
    rid=c.post('/api/run',json={"domain":"nlp","train_id":ds,"features":[{"name":f}],"model":{"name":m},"save_model":True}).json()['run_id']
    while c.get(f'/api/runs/{rid}').json()['status'] in ('queued','running'): time.sleep(.2)
    r=c.get(f'/api/runs/{rid}').json(); assert r['status']=='done',(m,r.get('error'))
    assert c.post(f'/api/models/{rid}/predict',json={"texts":["great work"]}).status_code==200; print(m,round(r['result']['f1'],3))
assert c.get(f'/api/notebook?ids={rid}').status_code==200
assert c.post('/api/storage',json={"dir":"relative"}).status_code==400

# base learners follow the data: dense tabular -> forests; sparse text with negative values -> no naive Bayes
from backend import engine as E
rows="a,b,c,label\n"+"\n".join(f"{i%9},{(i*7)%11},{i%5},{'p' if (i%9)>4 else 'q'}" for i in range(150)); t=E.build_ds("tabular","tab","train","t.csv",rows.encode())["id"]
neg=next(k for k in c.get('/api/catalog').json()['nlp']['features'] if 'vader' in k)
def go(spec):
    rid=c.post('/api/run',json={"save_model":False,**spec}).json()['run_id']
    while c.get(f'/api/runs/{rid}').json()['status'] in ('queued','running'): time.sleep(.2)
    r=c.get(f'/api/runs/{rid}').json(); assert r['status']=='done',(spec['model'],r.get('error')); return r
for m in ("voting","stacking","blending"):
    go({"domain":"tabular","train_id":t,"features":[{"name":"standard"}],"model":{"name":m}})
    go({"domain":"nlp","train_id":ds,"features":[{"name":"tfidf"},{"name":neg}],"model":{"name":m}})
import numpy as np, scipy.sparse as sp
assert [n for n,_ in E._bases(False)]==["lr","rf","et"] and [n for n,_ in E._pick(sp.csr_matrix(np.array([[1.,0],[0,2]])))]==["lr","nb","svm"] and [n for n,_ in E._pick(sp.csr_matrix(np.array([[-1.,0],[0,2]])))]==["lr","svm"]
print("MODELS TEST PASSED")
