"""python tests/assistant_test.py  - the assistant in built-in mode and with a stand-in language model."""
import os,sys,tempfile,json,time; os.environ['AIRS_DATA']=tempfile.mkdtemp(); os.environ['ELIZA_TESTING']='1'; sys.path.insert(0,os.path.join(os.path.dirname(__file__),'..'))
from fastapi.testclient import TestClient
from backend.app import app
from backend import assistant as A
c=TestClient(app)
def ask(msg,domain="nlp",model="tf_nlp",runs=None,datasets=1):
    r=c.post('/api/chat',json={"message":msg,"context":{"domain":domain,"model":model,"runs":runs or [],"datasets":datasets}}); assert r.status_code==200,r.text; return r.json()
S=lambda m,d="nlp",**k: ask(m,d,**k)['spec']
# --- built-in mode: settings are extracted correctly
s=S("lowercase, remove stopwords, tf-idf, linear svm with C=10, grid search, then run it")
assert s['preprocess']==['lowercase','remove_stopwords'] and s['features']==['tfidf'] and s['model']=='linear_svc' and s['hpo']=='grid' and s['model_params']=={'C':'10'} and s['run'] is True
s=S("Fine-tune BERT for 3 epochs with batch size 16"); assert s['model']=='tf_nlp' and s['model_params']=={'epochs':'3','batch_size':'16'}
assert S("random forest with 300 trees and 5-fold cross validation")['model_params']=={'n_estimators':'300'} and S("random forest with 5-fold cross validation")['protocol']=={'type':'kfold','k':5}
assert S("bilstm with 5 epochs")=={'model':'bilstm','model_params':{'epochs':'5'},'features':['token_ids']} and S("cnn-bilstm")['model']=='cnn_bilstm' and S("LSTM")['model']=='lstm'    # never read as each other; sequence models get their feature step
assert S("stacking ensemble")['model']=='stacking' and S("voting")['model']=='voting' and S("blending")['model']=='blending' and S("adaboost")['model']=='adaboost' and S("extra trees")['model']=='extra_trees'
assert S("xgboost","tabular")['model']=='gb' and 'not built in' in ask("xgboost","tabular")['reply']
assert S("remove stop words and stem words")['preprocess']==['remove_stopwords','stem'] and S("character n-grams")['features']==['char_tfidf']
assert S("logistic regression with 10 seeds","tabular")['protocol']=={'type':'seeds','n_seeds':10} and S("do an ablation study")=={'analysis':'ablation'}
assert S("learning rate 2e-5 and 4 epochs for bert")['model_params']=={'lr':'2e-5','epochs':'4'}
# --- questions are answered, not turned into settings; help and greetings work; nothing ever claims to have started
r=ask("why is svm worse?"); assert r['spec']=={} 
r=ask("how do I get started?"); assert r['spec']=={} and 'Use demo data' in r['reply'] and ask("")['reply']==r['reply']
assert ask("hello")['spec']=={} and "could not map" in ask("zzz qqq")['reply'] and ask("zzz qqq")['spec']=={}
r=ask("run"); assert r['spec']=={'run':True} and 'Nothing has started' in r['reply']
r=ask("train logistic regression and run"); assert r['spec']['run'] is True and 'Nothing has started' in r['reply'] and 'Running now' not in r['reply']
assert ask("what should I try next?")['reply'].startswith("Run a baseline first")
assert ask("explain my results")['reply']=="No finished runs yet. Run an experiment first."
# --- next-step answers are grounded in the real advisor and a real run
ds=c.post('/api/datasets/demo/nlp').json()['id']
rid=c.post('/api/run',json={"domain":"nlp","train_id":ds,"features":[{"name":"tfidf"}],"model":{"name":"logreg"}}).json()['run_id']
while c.get(f'/api/runs/{rid}').json()['status'] in ('queued','running'): time.sleep(.2)
R=c.get(f'/api/runs/{rid}').json(); runs=[{"id":rid,"model":"logreg","f1":R['result']['f1'],"accuracy":R['result']['accuracy']}]
n=ask("what should I try next?",runs=runs)['reply']; assert 'Approve and run' in n and ('grid search' in n or 'cross-validation' in n or 'duplicated' in n),n
assert f"run {rid}" in ask("which is the best model?",runs=runs)['reply']
# --- suggestions: every chip is a prompt the assistant understands
for dom in ("nlp","cv","tabular"):
    sg=c.get(f'/api/chat/suggestions?domain={dom}&runs=0&datasets=1').json(); assert 4<=len(sg)<=6 and all(x['label'] and x['prompt'] for x in sg)
    for x in sg: assert ask(x['prompt'],dom)['spec'],(dom,x)
first=c.get('/api/chat/suggestions?domain=nlp&runs=0&datasets=0').json(); assert first[0]['prompt']=='how do I get started?' and len(first)<=6
withruns=c.get('/api/chat/suggestions?domain=nlp&runs=3&datasets=1').json(); assert [x['prompt'] for x in withruns[:2]]==['explain my results','what should I try next?']
# --- stand-in language model: tolerant of messy replies, never trusted blindly, never starts a run
before=len(c.get('/api/runs').json()); A.set_cfg({"provider":"openai","base_url":"http://x","model":"m"}); calls=[]
def fake(reply):
    def f(cfg,msgs,json_mode=True): calls.append(msgs); return reply() if callable(reply) else reply
    return f
A.llm=fake('```json\n{"reply":"Done.","spec":{"preprocess":["lowercase","evil_step"],"features":["tfidf"],"model":"bilstm","hpo":"grid","run":true,"model_params":{"epochs":"4","bogus":9}}}\n```')
r=ask("anything"); assert r['spec']['preprocess']==['lowercase'] and r['spec']['model']=='bilstm' and r['spec']['features']==['token_ids'] and r['spec']['model_params']=={'epochs':4} and r['spec']['run'] is True and 'Word sequences' in r['reply']
assert "advisor" in calls[-1][0]['content'] and "Never claim a run has started" in calls[-1][0]['content']
A.llm=fake("Sure, a linear SVM is a good start."); r=ask("tell me about svm"); assert r['reply'].startswith("Sure") and isinstance(r['spec'],dict)              # plain-text answer
A.llm=fake(lambda: (_ for _ in ()).throw(RuntimeError("HTTP 401: bad key"))); r=ask("lowercase and tf-idf"); assert "Assistant model error" in r['reply'] and r['spec']['features']==['tfidf']   # falls back to built-in mode
def loading(): raise A.Loading("Loading model.")
A.llm=fake(loading); r=ask("random forest"); assert "Using basic mode meanwhile" in r['reply'] and r['spec']['model']=='rf'
A.llm=fake('{"reply": "x" , "spec": {"model": "../../etc/passwd", "preprocess": "rm -rf"}}'); r=ask("lowercase"); assert r['spec']=={'preprocess':['lowercase']}                  # junk from the model is dropped
assert len(c.get('/api/runs').json())==before                                                  # the assistant never started a run by itself
print("ASSISTANT TEST PASSED")
