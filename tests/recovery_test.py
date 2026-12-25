"""python tests/recovery_test.py"""
import os,sys,tempfile,json,time; os.environ['AIRS_DATA']=tempfile.mkdtemp(); os.environ['ELIZA_TESTING']='1'; sys.path.insert(0,os.path.join(os.path.dirname(__file__),'..'))
from backend import engine as E
E.RUN_DIR.mkdir(parents=True,exist_ok=True)
spec={"domain":"nlp","train_id":"x","features":[{"name":"tfidf"}],"model":{"name":"logreg"}}
(E.RUN_DIR/"aaaa1111.json").write_text(json.dumps({"id":"aaaa1111","status":"running","spec":spec,"created":1,"log":[]}))
(E.RUN_DIR/"bbbb2222.json").write_text('{"id": "bbbb2222", "stat')          # half-written file
from fastapi.testclient import TestClient
from backend.app import app
c=TestClient(app); runs={r['id']:r for r in c.get('/api/runs').json()}
assert runs['aaaa1111']['status']=='interrupted' and 'bbbb2222' not in runs
ds=c.post('/api/datasets/demo/nlp').json()['id']; spec["train_id"]=ds
rid=c.post('/api/run',json=spec).json()['run_id']
assert (E.RUN_DIR/f"{rid}.json").exists()                                    # saved at queue time
while c.get(f'/api/runs/{rid}').json()['status'] in ('queued','running'): time.sleep(.2)
assert c.get(f'/api/runs/{rid}').json()['status']=='done' and not list(E.RUN_DIR.glob("*.tmp"))
new=c.post('/api/runs/aaaa1111/rerun').json()['run_id']; assert new!=rid
assert c.post('/api/runs/nope/rerun').status_code==400 and c.post('/api/runs/deadbeef/rerun').status_code==404      # malformed id vs unknown run
print("RECOVERY TEST PASSED")
