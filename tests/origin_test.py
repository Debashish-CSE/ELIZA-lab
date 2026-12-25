"""python tests/origin_test.py  - the local API must not answer web pages, including DNS-rebinding ones."""
import os,sys,tempfile; os.environ['AIRS_DATA']=tempfile.mkdtemp(); os.environ['ELIZA_TESTING']='1'; sys.path.insert(0,os.path.join(os.path.dirname(__file__),'..'))
from fastapi.testclient import TestClient
from backend.app import app
c=TestClient(app,base_url="http://127.0.0.1:8765")
g=lambda path="/api/health",**h: c.get(path,headers=h).status_code
assert g()==200 and g(Host="localhost:8765")==200 and g(Host="[::1]:8765")==200 and g(Origin="tauri://localhost")==200 and g(Origin="http://tauri.localhost")==200
assert g(Host="evil.example:8765")==403 and g("/api/datasets",Host="evil.example")==403 and g(Host="127.0.0.1.evil.example:8765")==403      # DNS rebinding
assert g(Origin="https://evil.example")==403 and g(Origin="null")==403 and g(Origin="http://localhost:9999")==403
assert c.post("/api/plugins",headers={"Origin":"https://evil.example"},files={"file":("p.py",b"STEPS=[]")},data={"confirm":"yes"}).status_code==403    # cross-site form post
assert c.post("/api/plugins",headers={"Host":"evil.example"},files={"file":("p.py",b"STEPS=[]")},data={"confirm":"yes"}).status_code==403
print("ORIGIN TEST PASSED")
