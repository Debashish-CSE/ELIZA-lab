"""python tests/scale_test.py"""
import os,sys,tempfile,time,json,uuid,copy; os.environ['AIRS_DATA']=tempfile.mkdtemp(); os.environ['ELIZA_TESTING']='1'; sys.path.insert(0,os.path.join(os.path.dirname(__file__),'..'))
from fastapi.testclient import TestClient
from backend.app import app, _ids
from backend import engine as E
c=TestClient(app); ds=c.post('/api/datasets/demo/nlp').json()['id']
rid=c.post('/api/run',json={"domain":"nlp","train_id":ds,"features":[{"name":"tfidf"}],"model":{"name":"logreg"}}).json()['run_id']
while c.get(f'/api/runs/{rid}').json()['status'] in ('queued','running'): time.sleep(.2)
R=json.loads((E.RUN_DIR/f"{rid}.json").read_text())
for k in range(int(os.environ.get("N","1500"))):
    r=copy.deepcopy(R); r['id']=uuid.uuid4().hex[:8]; r['created']=R['created']-k-1; p=E.RUN_DIR/f"{r['id']}.json"; p.write_text(json.dumps(r)); os.utime(p,(time.time()-k-10,)*2)
assert len(c.get('/api/runs').json())==300 and len(c.get('/api/runs?limit=5').json())==5 and len(c.get('/api/runs?limit=999999').json())==1501
assert rid in [r['id'] for r in c.get('/api/runs?limit=1').json()]                     # the newest run is always first in line
c.get('/api/runs'); t=time.time(); c.get('/api/runs'); ms=(time.time()-t)*1000; assert ms<600,ms                   # warm default list stays fast with 1500 runs on disk
assert len(_ids(""))==1501                                                                                          # "export all" is not limited
print("SCALE TEST PASSED", round(ms), "ms")
