"""python tests/capsule_test.py"""
import os,sys,tempfile,json,time,io,zipfile; os.environ['AIRS_DATA']=tempfile.mkdtemp(); os.environ['ELIZA_TESTING']='1'; sys.path.insert(0,os.path.join(os.path.dirname(__file__),'..'))
from fastapi.testclient import TestClient
from backend.app import app
c=TestClient(app)
ds=c.post('/api/datasets/demo/nlp').json()['id']
rid=c.post('/api/run',json={"domain":"nlp","train_id":ds,"features":[{"name":"tfidf"}],"model":{"name":"logreg"},"seed":7}).json()['run_id']
def wait(r):
    while c.get(f'/api/runs/{r}').json()['status'] in ('queued','running'): time.sleep(.2)
wait(rid); z=c.get(f'/api/capsule?ids={rid}'); assert z.status_code==200
names=zipfile.ZipFile(io.BytesIO(z.content)).namelist(); assert 'manifest.json' in names and 'results.csv' in names
cap=c.post('/api/capsules',files={'file':('c.zip',z.content)}).json(); r=cap['runs'][0]; assert r['matches'][0]['id']==ds and r['spec']['seed']==7
new=c.post(f"/api/capsules/{cap['cid']}/verify",json={"run":rid,"dataset_id":ds}).json()['run_id']; wait(new)
k=c.get(f"/api/capsules/{cap['cid']}/check/{new}").json(); assert k['verdict']=='reproduced exactly' and k['env_changes']=={},k
assert c.get(f"/api/capsules/{cap['cid']}/check/{rid}").status_code==404                      # an ordinary run is not a verification run
assert c.post('/api/capsules',files={'file':('x.zip',b'nope')}).status_code==400
b=io.BytesIO(); zipfile.ZipFile(b,'w').writestr('other.txt','x'); assert c.post('/api/capsules',files={'file':('x.zip',b.getvalue())}).status_code==400
assert c.get('/api/capsule?ids=../x').status_code==400 and c.post(f"/api/capsules/{cap['cid']}/verify",json={"run":rid,"dataset_id":"zzzzzzzz"}).status_code==400
PL="def up(t): return t.upper()\nSTEPS=[{'domain':'nlp','kind':'preprocess','id':'up','label':'Up','help':'x','fn':up}]\n"
assert c.post('/api/plugins',files={'file':('up.py',PL.encode())},data={"confirm":"yes"}).status_code==200
r2=c.post('/api/run',json={"domain":"nlp","train_id":ds,"preprocess":[{"name":"x_up"}],"features":[{"name":"tfidf"}],"model":{"name":"logreg"}}).json()['run_id']; wait(r2)
z2=c.get(f'/api/capsule?ids={r2}').content; assert 'plugins/up.py' in zipfile.ZipFile(io.BytesIO(z2)).namelist()
cap2=c.post('/api/capsules',files={'file':('c.zip',z2)}).json(); assert cap2['plugins'][0]['file']=='up.py'
v0=c.post(f"/api/capsules/{cap2['cid']}/verify",json={"run":r2,"dataset_id":ds}); assert v0.status_code==200; wait(v0.json()['run_id'])
c.delete('/api/plugins/up.py'); v=c.post(f"/api/capsules/{cap2['cid']}/verify",json={"run":r2,"dataset_id":ds}); assert v.status_code==400 and 'up.py' in v.text
print("CAPSULE TEST PASSED")
