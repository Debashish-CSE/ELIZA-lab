"""python tests/resume_test.py  - a killed LSTM run resumes from its last epoch and ends exactly where an uninterrupted run does."""
import os,sys,tempfile,time,importlib.util
if importlib.util.find_spec("torch") is None: print("RESUME TEST SKIPPED (PyTorch is not installed)"); sys.exit(0)
import os,sys,tempfile,time; os.environ['AIRS_DATA']=tempfile.mkdtemp(); os.environ['ELIZA_TESTING']='1'; sys.path.insert(0,os.path.join(os.path.dirname(__file__),'..'))
from fastapi.testclient import TestClient
from backend.app import app
from backend import engine as E, runner as RN
c=TestClient(app); ds=c.post('/api/datasets/demo/nlp').json()['id']
spec={"domain":"nlp","train_id":ds,"features":[{"name":"token_ids"}],"model":{"name":"bilstm","params":{"epochs":6,"embed":16,"hidden":16}},"seed":3}
EPOCHS=[]; crash={"at":None}; orig=E.SeqNet._after_epoch
def hook(s,ep):
    EPOCHS.append(ep)
    if crash["at"] is not None and ep==crash["at"]: crash["at"]=None; raise RuntimeError("simulated crash")
E.SeqNet._after_epoch=hook
def wait(r):
    while c.get(f'/api/runs/{r}').json()['status'] in ('queued','running'): time.sleep(.2)
    return c.get(f'/api/runs/{r}').json()
base=wait(c.post('/api/run',json=spec).json()['run_id']); assert base['status']=='done' and EPOCHS==[0,1,2,3,4,5] and not (E.ROOT/"checkpoints"/base['id']).exists()   # finished runs leave no checkpoints
EPOCHS.clear(); crash["at"]=2
bad=wait(c.post('/api/run',json=spec).json()['run_id']); assert bad['status']=='error' and bad['resumable'] and EPOCHS==[0,1,2],bad
assert len(list((E.ROOT/"checkpoints"/bad['id']).glob("*.pt")))==1
EPOCHS.clear(); new=wait(c.post(f"/api/runs/{bad['id']}/rerun",json={"resume":True}).json()['run_id'])
assert new['status']=='done' and EPOCHS==[3,4,5],EPOCHS                                  # only the missing epochs were trained
assert new['result']['f1']==base['result']['f1'] and new['result']['accuracy']==base['result']['accuracy']      # identical to the uninterrupted run
assert not (E.ROOT/"checkpoints"/bad['id']).exists() and c.get(f"/api/runs/{bad['id']}").json()['resumable'] is False
EPOCHS.clear(); crash["at"]=1; bad2=wait(c.post('/api/run',json=spec).json()['run_id']); EPOCHS.clear()
fresh=wait(c.post(f"/api/runs/{bad2['id']}/rerun",json={}).json()['run_id']); assert fresh['status']=='done' and EPOCHS==[0,1,2,3,4,5]     # plain Re-run starts from scratch
EPOCHS.clear(); crash["at"]=1; bad3=wait(c.post('/api/run',json=spec).json()['run_id'])
import torch; p=next((E.ROOT/"checkpoints"/bad3['id']).glob("*.pt")); st=torch.load(p,weights_only=True); st["sig"]="different-configuration"; torch.save(st,p)       # checkpoint from another configuration
EPOCHS.clear(); r3=wait(c.post(f"/api/runs/{bad3['id']}/rerun",json={"resume":True}).json()['run_id']); assert r3['status']=='done' and EPOCHS==[0,1,2,3,4,5]    # ignored, not mixed in
E.SeqNet._after_epoch=orig
print("RESUME TEST PASSED")
