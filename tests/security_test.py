"""python tests/security_test.py"""
import os,sys,tempfile,json; os.environ['AIRS_DATA']=tempfile.mkdtemp(); os.environ['ELIZA_TESTING']='1'; sys.path.insert(0,os.path.join(os.path.dirname(__file__),'..'))
import keyring
from keyring.backend import KeyringBackend
class Mem(KeyringBackend):
    priority=1; d={}
    def get_password(s,a,b): return s.d.get((a,b))
    def set_password(s,a,b,c): s.d[(a,b)]=c
    def delete_password(s,a,b): s.d.pop((a,b),None)
keyring.set_keyring(Mem())
from fastapi.testclient import TestClient
from backend.app import app
from backend import assistant as A, engine as E
c=TestClient(app,raise_server_exceptions=False)
A.CFG.write_text(json.dumps({"provider":"openai","base_url":"http://x","model":"m","api_key":"OLDSECRET"}))      # legacy plain-text key
assert A.get_cfg()["api_key"]=="OLDSECRET" and "OLDSECRET" not in A.CFG.read_text()
c.post('/api/assistant',json={"api_key":"NEWSECRET"}); r=c.get('/api/assistant')
assert "NEWSECRET" not in A.CFG.read_text() and "NEWSECRET" not in r.text and r.json()['has_key'] and A.get_cfg()["api_key"]=="NEWSECRET"
keyring.set_keyring(keyring.backends.fail.Keyring())                                                              # no credential store: file fallback
A.set_cfg({"api_key":"FALLBACK"}); assert A.get_cfg()["api_key"]=="FALLBACK"
ds=c.post('/api/datasets/demo/nlp').json()['id']; import time
rid=c.post('/api/run',json={"domain":"nlp","train_id":ds,"features":[{"name":"tfidf"}],"model":{"name":"logreg"},"save_model":True}).json()['run_id']
while c.get(f'/api/runs/{rid}').json()['status'] in ('queued','running'): time.sleep(.2)
assert c.post(f'/api/models/{rid}/predict',json={"texts":["good"]}).status_code==200
p=E.ROOT/"models"/rid/"model.pkl"; p.write_bytes(p.read_bytes()+b"x")
assert c.post(f'/api/models/{rid}/predict',json={"texts":["good"]}).status_code!=200
print("SECURITY TEST PASSED")
