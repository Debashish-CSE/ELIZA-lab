"""python tests/rag_test.py"""
import os,sys,tempfile; os.environ['AIRS_DATA']=tempfile.mkdtemp(); os.environ['ELIZA_TESTING']='1'; sys.path.insert(0,os.path.join(os.path.dirname(__file__),'..'))
from fastapi.testclient import TestClient
from backend.app import app
from backend import assistant as A
c=TestClient(app)
for n,t in (("a.txt","The Eiffel tower is in Paris. "*5),("b.txt","Photosynthesis turns light into chemical energy. "*5)): assert c.post('/api/rag/docs',files={'file':(n,t.encode())}).status_code==200
r=c.post('/api/rag/ask',json={"question":"where is the eiffel tower","k":1}).json(); assert r['passages'][0]['doc']=='a.txt' and r['answer'] is None
r=c.post('/api/rag/evaluate',json={"tests":"eiffel tower? | paris\nwhat is photosynthesis | chemical energy","k":1}).json(); assert r['hit_rate']==1 and r['mrr']==1
assert len(c.get('/api/rag/runs').json())==1
A.set_cfg({"provider":"openai"}); A.llm=lambda cfg,m,json_mode=True:"Paris [1]"
assert c.post('/api/rag/ask',json={"question":"eiffel"}).json()['answer']=="Paris [1]"
assert c.post('/api/rag/docs',files={'file':('x.exe',b'1')}).status_code==400 and c.get('/api/rag/docs?project=../x').status_code==400
print("RAG TEST PASSED")
