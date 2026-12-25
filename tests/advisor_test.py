"""python tests/advisor_test.py"""
import os,sys,tempfile,time; os.environ['AIRS_DATA']=tempfile.mkdtemp(); os.environ['ELIZA_TESTING']='1'; sys.path.insert(0,os.path.join(os.path.dirname(__file__),'..'))
from fastapi.testclient import TestClient
from backend.app import app
c=TestClient(app); ds=c.post('/api/datasets/demo/nlp').json()['id']
def run(spec):
    rid=c.post('/api/run',json=spec).json()['run_id']
    while c.get(f'/api/runs/{rid}').json()['status'] in ('queued','running'): time.sleep(.2)
    return rid
rid=run({"domain":"nlp","train_id":ds,"features":[{"name":"tfidf"}],"model":{"name":"logreg"}})
s=c.get(f'/api/advisor/{rid}').json(); ids=[x['id'] for x in s]
assert ids[0]=='leakage' and not s[0]['runnable'] and {'hpo','char','model_linear_svc','cv'} <= set(ids),ids
assert all('why' in x and x['why'] for x in s) and 'spec' not in s[0]
new=c.post(f'/api/advisor/{rid}/run',json={"id":"char"}).json()['run_id']
while c.get(f'/api/runs/{new}').json()['status'] in ('queued','running'): time.sleep(.2)
n=c.get(f'/api/runs/{new}').json(); assert n['status']=='done' and n['spec']['parent_run']==rid and [f['name'] for f in n['spec']['features']]==['tfidf','char_tfidf']
assert c.post(f'/api/advisor/{rid}/run',json={"id":"leakage"}).status_code==400 and c.post(f'/api/advisor/{rid}/run',json={"id":"nope"}).status_code==400
assert c.get('/api/advisor/../x').status_code in (400,404) and c.get('/api/advisor/zzzzzzzz').status_code==400
print("ADVISOR TEST PASSED")
