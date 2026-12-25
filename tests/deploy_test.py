"""python tests/deploy_test.py"""
import os,sys,tempfile,time,io,zipfile,subprocess,json,urllib.request,urllib.error; os.environ['AIRS_DATA']=tempfile.mkdtemp(); os.environ['ELIZA_TESTING']='1'; sys.path.insert(0,os.path.join(os.path.dirname(__file__),'..'))
from fastapi.testclient import TestClient
from backend.app import app
c=TestClient(app); ds=c.post('/api/datasets/demo/nlp').json()['id']
PL="def up(t): return t.upper()\nSTEPS=[{'domain':'nlp','kind':'preprocess','id':'up','label':'Up','help':'x','fn':up}]\n"
assert c.post('/api/plugins',files={'file':('up.py',PL.encode())},data={"confirm":"yes"}).status_code==200
def train(pre):
    rid=c.post('/api/run',json={"domain":"nlp","train_id":ds,"preprocess":pre,"features":[{"name":"tfidf"}],"model":{"name":"logreg"},"save_model":True}).json()['run_id']
    while c.get(f'/api/runs/{rid}').json()['status'] in ('queued','running'): time.sleep(.2)
    return rid
def serve(rid,port,key=""):
    d=tempfile.mkdtemp(); zipfile.ZipFile(io.BytesIO(c.get(f'/api/models/{rid}/deploy').content)).extractall(d)
    assert all(os.path.exists(os.path.join(d,f)) for f in ('serve.py','Dockerfile','requirements.txt','README.md','backend/engine.py')) and not os.path.exists(os.path.join(d,'backend/app.py'))
    env={**os.environ,"ELIZA_API_KEY":key}; env.pop("AIRS_DATA",None)
    p=subprocess.Popen([sys.executable,"-m","uvicorn","serve:app","--port",str(port)],cwd=d,env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    for _ in range(60):
        try: urllib.request.urlopen(f"http://127.0.0.1:{port}/health"); return p,d
        except Exception: time.sleep(.5)
    p.kill(); raise AssertionError("server did not start")
def post(port,body,key=None):
    h={"Content-Type":"application/json",**({"X-API-Key":key} if key is not None else {})}
    try: return 200,json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/predict",json.dumps(body).encode(),h)))
    except urllib.error.HTTPError as e: return e.code,None
texts=["great wonderful result","poor work and dreadful ideas"]
r1=train([]); local=c.post(f'/api/models/{r1}/predict',json={"texts":texts}).json()
p,d=serve(r1,8791,"secret")
try:
    assert post(8791,{"texts":texts})[0]==401 and post(8791,{"texts":texts},"wrong")[0]==401
    code,out=post(8791,{"texts":texts},"secret"); assert code==200 and [(x['label'],x['confidence']) for x in out['predictions']]==[(x['label'],x['confidence']) for x in local['predictions']]
    def drift(): return json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8791/drift",headers={"X-API-Key":"secret"})))
    assert drift()['n']==2 and 'need at least 30' in drift()['status']
    from backend import engine as E; real=list(E.load_ds(ds)["X"]); post(8791,{"texts":real[:60]},"secret")
    g=drift(); assert g['status']=='stable' and g['n']==62,g
    import random; random.seed(1); weird=[" ".join("zq%d"%random.randrange(10**6) for _ in range(90)) for _ in range(60)]
    post(8791,{"texts":weird},"secret"); g=drift(); assert g['status']=='significant shift' and {s['signal'] for s in g['signals'] if s['status']=='significant shift'} >= {'text length'},g
    def get(path): return json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8791"+path,headers={"X-API-Key":"secret"})))
    def fb(ids,labs): return json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8791/feedback",json.dumps({"labels":dict(zip(ids,labs))}).encode(),{"Content-Type":"application/json","X-API-Key":"secret"})))
    truth=[str(v) for v in E.load_ds(ds)["y"]]; assert 'need at least 30' in get('/performance')['status']
    o=post(8791,{"texts":real[:60]},"secret")[1]; assert len(o['ids'])==60 and fb(o['ids'],truth[:60])['accepted']==60 and fb(["p999999"],["x"])['unknown_ids']==1
    pf=get('/performance'); assert pf['n_labeled']==60 and pf['status']=='consistent with the research split' and pf['accuracy']>0.8,pf
    o=post(8791,{"texts":real[:80]},"secret")[1]; flip={"Yes":"No","No":"Yes"}; fb(o['ids'],[flip[t] for t in truth[:80]])
    pf=get('/performance'); assert pf['status']=='significantly lower than the research split' and pf['accuracy']<0.6,pf
    assert post(8791,{"texts":["x"]*1001},"secret")[0]==400 and post(8791,{"nope":1},"secret")[0]==400
finally: p.kill()
r2=train([{"name":"x_up"}]); p,d=serve(r2,8792)
try:
    assert os.path.exists(os.path.join(d,'workspace/plugins/up.py')); code,out=post(8792,{"texts":texts}); assert code==200 and len(out['predictions'])==2
finally: p.kill()
assert c.get('/api/models/zzzzzzzz/deploy').status_code==404
print("DEPLOY TEST PASSED")
