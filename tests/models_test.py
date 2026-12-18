"""python tests/models_test.py  (sequence models are skipped without PyTorch)"""
import os,sys,time,tempfile,importlib.util; os.environ['AIRS_DATA']=tempfile.mkdtemp(); sys.path.insert(0,os.path.join(os.path.dirname(__file__),'..'))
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
