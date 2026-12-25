"""python tests/resources_test.py"""
import os,sys,tempfile,time; os.environ['AIRS_DATA']=tempfile.mkdtemp(); os.environ['ELIZA_TESTING']='1'; sys.path.insert(0,os.path.join(os.path.dirname(__file__),'..'))
from collections import namedtuple
from unittest import mock
from fastapi.testclient import TestClient
from backend.app import app
from backend import resources as RS
c=TestClient(app); r=c.get('/api/resources').json()
assert 0<=r['cpu']<=100 and r['ram']['total_gb']>0 and r['disk']['free_gb']>0 and r['cpu_threads']>=1 and (r['gpu'] is None or 'name' in r['gpu'])
U=namedtuple('U','total used free'); 
with mock.patch.object(RS.shutil,'disk_usage',return_value=U(100*2**30,99*2**30,1*2**30)): w=c.get('/api/resources').json()['warnings']
assert any('free where your data' in x for x in w)
RS._gpu.update(t=0.0,v=None)
with mock.patch.object(RS.shutil,'which',return_value='nvidia-smi'), mock.patch.object(RS.subprocess,'run',return_value=mock.Mock(stdout="NVIDIA Test GPU, 37, 2048, 8192\n")): g=c.get('/api/resources').json()['gpu']
assert g=={'name':'NVIDIA Test GPU','util':37.0,'mem_used_mb':2048.0,'mem_total_mb':8192.0}
RS._gpu.update(t=0.0,v=None)
with mock.patch.object(RS.shutil,'which',return_value='nvidia-smi'), mock.patch.object(RS.subprocess,'run',side_effect=OSError("boom")): assert c.get('/api/resources').json()['gpu'] is None   # a broken driver never breaks the bar
ds=c.post('/api/datasets/demo/nlp').json()['id']
rid=c.post('/api/run',json={"domain":"nlp","train_id":ds,"features":[{"name":"tfidf"}],"model":{"name":"logreg"}}).json()['run_id']
while c.get(f'/api/runs/{rid}').json()['status'] in ('queued','running'): time.sleep(.2)
R=c.get(f'/api/runs/{rid}').json(); assert R['status']=='done' and R['peak_mem_mb']>50,R.get('peak_mem_mb')
print("RESOURCES TEST PASSED")
