"""python tests/plugins_test.py"""
import os,sys,tempfile,time; os.environ['AIRS_DATA']=tempfile.mkdtemp(); os.environ['ELIZA_TESTING']='1'; sys.path.insert(0,os.path.join(os.path.dirname(__file__),'..'))
from fastapi.testclient import TestClient
from backend.app import app
c=TestClient(app)
PL='''
from sklearn.linear_model import LogisticRegression
def shout(t): return t.upper()
class Len:
    def fit(self,X,y=None): return self
    def transform(self,X): return [[len(t)] for t in X]
    def names(self): return ["len"]
STEPS=[{"domain":"nlp","kind":"preprocess","id":"shout","label":"Shout","help":"x","fn":shout},
 {"domain":"nlp","kind":"feature","id":"len","label":"Length","help":"x","factory":Len},
 {"domain":"nlp","kind":"model","id":"lr2","label":"LR plugin","help":"x","builder":lambda C=1.0:LogisticRegression(C=float(C),max_iter=500),"params":{"C":{"type":"float","default":1.0,"help":"c"}},"grid":{"C":[1,10]}}]
'''
up=lambda n,t,conf="yes":c.post('/api/plugins',files={'file':(n,t.encode())},data={"confirm":conf})
assert up('p.py',PL,"").status_code==400                                     # explicit confirmation is required
r=up('p.py',PL); assert r.status_code==200 and set(r.json()['steps'])=={'x_shout','x_len','x_lr2'},r.text
cat=c.get('/api/catalog').json()['nlp']; assert 'x_shout' in cat['preprocess'] and 'x_len' in cat['features'] and 'x_lr2' in cat['models']
ds=c.post('/api/datasets/demo/nlp').json()['id']
rid=c.post('/api/run',json={"domain":"nlp","train_id":ds,"preprocess":[{"name":"x_shout"}],"features":[{"name":"x_len"},{"name":"tfidf"}],"model":{"name":"x_lr2","params":{"C":2}}}).json()['run_id']
while c.get(f'/api/runs/{rid}').json()['status'] in ('queued','running'): time.sleep(.2)
r=c.get(f'/api/runs/{rid}').json(); assert r['status']=='done',r.get('error')
b=up('bad.py','def (:'); assert b.status_code==400 and 'rejected' in b.text and not any(p['file']=='bad.py' for p in c.get('/api/plugins').json())
assert up('dup.py','STEPS=[{"domain":"nlp","kind":"preprocess","id":"shout","label":"a","fn":str}]').status_code==400      # cannot clobber an existing step
assert up('x.txt','1').status_code==400 and up('big.py','#'*300000).status_code==413 and 'STEPS' in c.get('/api/plugins/template').text
assert c.delete('/api/plugins/p.py').status_code==200 and 'x_shout' not in c.get('/api/catalog').json()['nlp']['preprocess'] and 'x_lr2' not in c.get('/api/catalog').json()['nlp']['models']
t=up('t.py',c.get('/api/plugins/template').text); assert t.status_code==200 and 'x_strip_digits' in t.json()['steps']
print("PLUGINS TEST PASSED")
