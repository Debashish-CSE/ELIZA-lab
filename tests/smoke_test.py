"""End-to-end backend smoke test: python tests/smoke_test.py   (needs no GPU / PyTorch; transformer path uses a stub)."""
import os,sys,time,json,io,tempfile; os.environ['AIRS_DATA']=tempfile.mkdtemp(); os.environ['ELIZA_TESTING']='1'; sys.path.insert(0,os.path.join(os.path.dirname(__file__),'..'))
import numpy as np
from fastapi.testclient import TestClient
from backend.app import app
from backend import runner as RN, core
c=TestClient(app)
def ds(dom): c.post(f'/api/datasets/demo/{dom}'); return [x for x in c.get('/api/datasets').json() if x['domain']==dom][-1]['id']
def go(spec):
    rid=c.post('/api/run',json=spec).json()['run_id']
    while c.get(f'/api/runs/{rid}').json()['status'] in ('queued','running'): time.sleep(.2)
    r=c.get(f'/api/runs/{rid}').json(); assert r['status']=='done',r.get('error'); return r
rng0=np.random.default_rng(1); V=[f"w{i}" for i in range(60)]; rows=["text,label"]
for i in range(400):
    lab=i%2; w=list(rng0.choice(V,10))+([("good" if lab else "bad")] if rng0.random()<.65 else [])+(["!!!"] if rng0.random()<.3 else []); rng0.shuffle(w)
    if rng0.random()<.08: lab=1-lab
    rows.append(" ".join(w)+","+("Yes" if lab else "No"))
sid=c.post('/api/datasets',files={'file':('noisy.csv',"\n".join(rows).encode())},data={'domain':'nlp'}).json()['id']
F=[{"name":n} for n in ["tfidf","vader","readability","handcrafted"]]
base={"domain":"nlp","train_id":sid,"seed":7,"preprocess":[{"name":"lowercase"},{"name":"remove_stopwords"}],"features":F,"model":{"name":"logreg"},"hpo":{"method":"none"}}
t=time.time(); a=go(base); t1=time.time()-t
r=a['result']; print("1 holdout :",{k:round(r[k],3) for k in ("f1","mcc","roc_auc","ece")},"ci95 f1",[round(x,3) for x in r['ci95']['f1']],"top_features",bool(a['top_features']),"errors",len(a['errors']),"has_features",a.get('has_features'),"env",a['env']['scikit_learn'],"dup-warn",a['warnings'])
t=time.time(); b=go({**base,"model":{"name":"linear_svc"}}); t2=time.time()-t
print("2 cache   :", [l for l in b['log'] if 'cache' in l][:1], f"{t1:.1f}s -> {t2:.1f}s")
k=go({**base,"protocol":{"type":"kfold","k":3}}); print("3 kfold   : n_splits",k['result']['n_splits'],"f1 %.3f ± %.3f"%(k['result']['f1'],k['result']['std']['f1']))
sd=go({**base,"protocol":{"type":"seeds","n_seeds":3}}); print("4 seeds   : per-split f1",[round(x,3) for x in sd['result']['per_split']['f1']])
ab=go({**base,"analysis":"ablation"}); print("5 ablation:",[(r['variant'],round(r['delta_f1'],3)) for r in ab['analysis']['rows']])
lc=go({**base,"analysis":"learning_curve"}); print("6 learning:",[(r['n_train'],round(r['f1'],3)) for r in lc['analysis']['rows']])
print("7 compare :",c.get(f"/api/compare?a={a['id']}&b={b['id']}").json())
k2=go({**base,"model":{"name":"linear_svc"},"protocol":{"type":"kfold","k":3}}); print("   kfold cmp:",c.get(f"/api/compare?a={k['id']}&b={k2['id']}").json())
print("   mismatch :",c.get(f"/api/compare?a={a['id']}&b={k['id']}").json()['note'][:60])
sv=go({**base,"protocol":{"type":"kfold","k":3},"save_model":True}); print("8 save+kfold refit:",[l for l in sv['log'] if 'saved' in l])
print("   predict  :",c.post(f"/api/models/{sv['id']}/predict",json={"texts":["what a great wonderful day","awful horrible"]}).json()['predictions'])
# restart simulation: memory cleared -> disk fallback
RN.RUNS.clear(); print("9 disk fallback:",c.get(f"/api/runs/{a['id']}").status_code, len(c.get('/api/runs').json()), 'log' in c.get('/api/runs').json()[0])
print("   note     :",c.post(f"/api/runs/{a['id']}/note",json={"note":"baseline"}).json(), c.get(f"/api/runs/{a['id']}").json()['note'])
print("   latex    :",c.get(f"/api/export/latex?ids={a['id']},{k['id']}").text.split('\n')[7][:90])
print("   csv      :",c.get("/api/export/csv").text.split('\n')[0][:80])
# dedupe + tabular categorical + schema inference
rng=np.random.default_rng(0); n=240; age=rng.integers(18,70,n); city=rng.choice(["a","b","c"],n); lab=np.where((age>40)^(city=="a"),"yes","no")
csv="age,city,label\n"+"\n".join(f"{x},{y},{z}" for x,y,z in zip(age,city,lab))
u1=c.post('/api/datasets',files={'file':('t.csv',csv.encode())},data={'domain':'tabular','col2':'label'}).json(); u2=c.post('/api/datasets',files={'file':('t.csv',csv.encode())},data={'domain':'tabular','col2':'label'}).json()
print("10 dedupe :",u1['id']==u2['id'],u2['deduplicated']); 
tb=go({"domain":"tabular","train_id":u1['id'],"features":[{"name":"standard"}],"model":{"name":"rf"},"hpo":{"method":"none"},"save_model":True}); print("   tabular f1 %.3f"%tb['result']['f1'], "top:",tb['top_features']['top'][:2])
p=c.post(f"/api/models/{tb['id']}/predict_file",files={'file':('n.csv',b"age,city\n60,a\n30,z\n")},data={'col':''}).json(); print("   unseen category ok:",p['predictions'])
print("11 origin :",c.get('/api/health',headers={'Origin':'https://evil.example'}).status_code, c.get('/api/health',headers={'Origin':'http://tauri.localhost'}).status_code, c.get('/api/runs/..%2f..').status_code)
# transformer plumbing with a fake trainer (no torch/GPU in this sandbox)
def fake(R,log,dom,Xtr,ytr,Xte,kw,hpo,seed,out):
    cl=sorted(set(map(str,ytr))); P=np.random.default_rng(seed).dirichlet(np.ones(len(cl)),len(Xte)); R["history"].append({"trial":1,"epoch":1,"train_loss":.5,"val_f1":.6}); return np.array([cl[i] for i in P.argmax(1)]),None,P,cl
core.run_transformer=fake
tf=go({**base,"features":[],"model":{"name":"tf_nlp"},"protocol":{"type":"seeds","n_seeds":2}}); print("12 transformer path:",round(tf['result']['f1'],3),tf['result']['ece'] is not None,tf['history'][:1])
print(c.get('/api/notebook?ids=%s,%s,%s'%(a['id'],ab['id'],tb['id'])).status_code)
open(os.path.join(os.environ['AIRS_DATA'],'eliza_smoke.ipynb'),'w').write(c.get('/api/notebook?ids=%s,%s,%s,%s'%(a['id'],k['id'],ab['id'],tb['id'])).text)
print("SMOKE TEST PASSED; app F1:",{x['id']:round(x['result']['f1'],4) for x in (a,k,ab,tb)})
