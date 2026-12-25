"""python tests/notebook_export_test.py  - exports a notebook that uses a plugin, then EXECUTES it outside the app."""
import os,sys,tempfile,time,json; os.environ['AIRS_DATA']=tempfile.mkdtemp(); os.environ['ELIZA_TESTING']='1'; sys.path.insert(0,os.path.join(os.path.dirname(__file__),'..'))
from fastapi.testclient import TestClient
from backend.app import app
c=TestClient(app); ds=c.post('/api/datasets/demo/nlp').json()['id']
PL="def up(t): return t.upper()\nSTEPS=[{'domain':'nlp','kind':'preprocess','id':'up','label':'Up','help':'x','fn':up}]\n"
assert c.post('/api/plugins',files={'file':('up.py',PL.encode())},data={"confirm":"yes"}).status_code==200
rid=c.post('/api/run',json={"domain":"nlp","train_id":ds,"preprocess":[{"name":"x_up"}],"features":[{"name":"tfidf"}],"model":{"name":"logreg"}}).json()['run_id']
while c.get(f'/api/runs/{rid}').json()['status'] in ('queued','running'): time.sleep(.2)
nb=c.get(f'/api/notebook?ids={rid}').json(); src=["".join(x['source']) for x in nb['cells'] if x['cell_type']=='code']; text=" ".join(src)
assert "_plugin_register(STEPS)" in text and "def up(t)" in text and 'x_up' in text
assert any("full access" in "".join(x['source']) for x in nb['cells'] if x['cell_type']=='markdown')
ns={"__name__":"__main__","display":lambda *a,**k:None}; import matplotlib; matplotlib.use("Agg"); os.chdir(tempfile.mkdtemp())
for s in src:
    s="\n".join(l for l in s.splitlines() if not l.lstrip().startswith(("%","!")) and not l.startswith("# GPU")); exec(compile(s,"<notebook cell>","exec"),ns)
r=ns['results'][rid]['result']; assert 0<=r['f1']<=1 and abs(r['f1']-c.get(f'/api/runs/{rid}').json()['result']['f1'])<1e-9
c.delete('/api/plugins/up.py'); nb=c.get(f'/api/notebook?ids={rid}').json(); assert any('no longer installed' in "".join(x['source']) for x in nb['cells'])
print("NOTEBOOK EXPORT TEST PASSED")
