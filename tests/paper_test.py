"""python tests/paper_test.py"""
import os,sys,tempfile,json; os.environ['AIRS_DATA']=tempfile.mkdtemp(); os.environ['ELIZA_TESTING']='1'; sys.path.insert(0,os.path.join(os.path.dirname(__file__),'..'))
from fastapi.testclient import TestClient
from backend.app import app
from backend import assistant as A
c=TestClient(app)
body="We lowercase all text and use TF-IDF features. A BiLSTM is trained for 5 epochs with batch size 64. We report 10-fold cross-validation. "*6
def mkpdf(text):
    objs=["<</Type/Catalog/Pages 2 0 R>>","<</Type/Pages/Kids[3 0 R]/Count 1>>","<</Type/Page/Parent 2 0 R/MediaBox[0 0 600 800]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>",None,"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>"]
    st=f"BT /F1 10 Tf 10 700 Td ({text}) Tj ET"; objs[3]=f"<</Length {len(st)}>>stream\n{st}\nendstream"
    out="%PDF-1.4\n"; offs=[]
    for n,o in enumerate(objs,1): offs.append(len(out)); out+=f"{n} 0 obj\n{o}\nendobj\n"
    x=len(out); out+=f"xref\n0 6\n0000000000 65535 f \n"+"".join(f"{o:010d} 00000 n \n" for o in offs)+f"trailer<</Size 6/Root 1 0 R>>\nstartxref\n{x}\n%%EOF"
    return out.encode()
pdf=mkpdf((body[:150]+" ")*2)
assert c.post('/api/paper',files={'file':('bad.pdf',b'not a pdf')}).status_code==400
r=c.post('/api/paper',files={'file':('p.pdf',pdf)}); assert r.status_code==200 and r.json()['chars']>=200,r.text
p=c.post('/api/paper',files={'file':('p.txt',body.encode())}).json()
k=c.post(f"/api/paper/{p['id']}/plan",json={"domain":"nlp"}).json(); assert k['source']=='keywords' and k['spec']['model']['name']=='bilstm' and k['spec']['features'][0]['name']=='token_ids' and k['spec']['protocol']['k']==10 and k['spec']['model']['params']['epochs']==5
A.set_cfg({"provider":"openai"})
A.llm=lambda cfg,m,json_mode=True: json.dumps({"preprocess":[{"name":"lowercase","quote":"We lowercase all text"},{"name":"magic","quote":"x"}],"features":[{"name":"api_embed"},{"name":"tfidf","params":{"ngram":"1,2","bogus":1},"quote":"made up sentence"}],
  "model":{"name":"bilstm","params":{"epochs":"5","lr":"fast"},"quote":"A BiLSTM is trained for 5 epochs"},"protocol":{"type":"kfold","k":10},"not_reproduced":["Attention layer"]})
k=c.post(f"/api/paper/{p['id']}/plan",json={"domain":"nlp"}).json(); g=" ".join(k['not_reproduced'])
assert k['source']=='assistant' and 'magic' in g and 'api_embed' in g and 'bogus' in g and "'lr'" in g and 'Attention layer' in g
v={i['name']:i['verified'] for i in k['items']}; assert v['lowercase'] and v['bilstm'] and not v['tfidf']
assert k['spec']['model']['params']=={'epochs':5} and [f['name'] for f in k['spec']['features']]==['token_ids'] and 'replaced' in ' '.join(k['not_reproduced'])
assert c.post('/api/paper/../x/plan',json={}).status_code in (404,405) and c.post('/api/paper/zzzzzzzz/plan',json={}).status_code==404
print("PAPER TEST PASSED")
