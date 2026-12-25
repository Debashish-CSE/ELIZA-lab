"""python tests/scorecard_test.py"""
import os,sys,tempfile,json,time; os.environ['AIRS_DATA']=tempfile.mkdtemp(); os.environ['ELIZA_TESTING']='1'; sys.path.insert(0,os.path.join(os.path.dirname(__file__),'..'))
from fastapi.testclient import TestClient
from backend.app import app
from backend import assistant as A
c=TestClient(app)
txt="Results. Our model reaches an accuracy of 91.2% and a macro-F1 of 0.87 on the test set. Precision was 0.90. "*3
p=c.post('/api/paper',files={'file':('p.txt',txt.encode())}).json()['id']
k=c.post(f'/api/paper/{p}/claims').json(); v={x['key']:x['value'] for x in k['claims']}
assert k['source']=='keywords' and v['accuracy']==0.912 and v['f1']==0.87 and all(x['verified'] for x in k['claims'])
ds=c.post('/api/datasets/demo/nlp').json()['id']
rid=c.post('/api/run',json={"domain":"nlp","train_id":ds,"features":[{"name":"tfidf"}],"model":{"name":"logreg"}}).json()['run_id']
while c.get(f'/api/runs/{rid}').json()['status'] in ('queued','running'): time.sleep(.2)
got=c.get(f'/api/runs/{rid}').json()['result']['f1']
card=c.post(f'/api/paper/{p}/scorecard',json={"run_id":rid,"claims":[{"metric":"f1","value":got},{"metric":"f1","value":got-0.3},{"metric":"mcc","value":got+0.3},{"metric":"recall","value":0.9}]}).json()
vs=[r['verdict'] for r in card['rows']]; assert vs==['consistent','higher than reported','lower than reported','not measured'] or vs[:3]==['consistent','higher than reported','lower than reported'],vs
assert 'same dataset' in card['caveat'] and len(c.get(f'/api/paper/{p}/scorecards').json())==1
assert c.post(f'/api/paper/{p}/scorecard',json={"run_id":"nope","claims":[]}).status_code==400
A.set_cfg({"provider":"openai"}); A.llm=lambda cfg,m,json_mode=True: json.dumps({"claims":[{"metric":"F1 score","value":87,"percent":True,"quote":"macro-F1 of 0.87"},{"metric":"accuracy","value":0.9,"quote":"invented sentence"},{"metric":"weirdness","value":3,"quote":"x"}]})
k=c.post(f'/api/paper/{p}/claims').json(); assert k['source']=='assistant' and len(k['claims'])==2 and k['claims'][0]['value']==0.87 and k['claims'][0]['verified'] and not k['claims'][1]['verified']
print("SCORECARD TEST PASSED")
