"""python tests/environment_test.py"""
import os,sys,tempfile; os.environ['AIRS_DATA']=tempfile.mkdtemp(); os.environ['ELIZA_TESTING']='1'; sys.path.insert(0,os.path.join(os.path.dirname(__file__),'..'))
from fastapi.testclient import TestClient
from backend.app import app
from backend import environment as EN
rows=EN.check(["numpy", "numpy>=9999", "definitely-not-a-package-xyz", "# c", "", "pywin32; sys_platform == 'nonexistent-os'", "bad !!"])
st=[(x['name'],x['status']) for x in rows]; assert st[0]==('numpy','ok') and st[1]==('numpy','wrong version') and st[2]==('definitely-not-a-package-xyz','missing') and st[3][1].startswith('unreadable') and len(st)==4,st
c=TestClient(app); e=c.get('/api/environment').json()
assert e['python'] and e['platform'] and any(p['name'].lower()=='numpy' and p['installed'] for p in e['packages']) and 'problems' in e and (e['advice'] is None or 'pip install' in e['advice'])
l=c.get('/api/environment/lock'); assert l.status_code==200 and l.text.startswith('# ELIZA Lab environment') and 'numpy==' in l.text and 'fastapi==' in l.text
print("ENVIRONMENT TEST PASSED")
