"""python tests/assistant_http_test.py  - the assistant talking to fake OpenAI-style and Ollama servers over real HTTP."""
import os,sys,tempfile,json,threading; os.environ['AIRS_DATA']=tempfile.mkdtemp(); os.environ['ELIZA_TESTING']='1'; sys.path.insert(0,os.path.join(os.path.dirname(__file__),'..'))
from http.server import BaseHTTPRequestHandler, HTTPServer
from fastapi.testclient import TestClient
from backend.app import app
SEEN=[]; MODE={"v":"ok"}
REPLY={"reply":"Set up a tuned SVM.","spec":{"preprocess":["lowercase"],"features":["tfidf"],"model":"linear_svc","hpo":"grid","model_params":{"C":10},"run":True}}
MODELS={"data":[{"id":"qwen/qwen3.8-27b:free","pricing":{"prompt":"0","completion":"0"}},{"id":"meta/llama-big","pricing":{"prompt":"0.5","completion":"1"}},{"id":"qwen/qwen-paid","pricing":{"prompt":"0.1","completion":"0.2"}},
 {"id":"mistral/free-one","pricing":{"prompt":"0","completion":"0"}},{"id":"openai/whisper-large-v3"},{"id":"models/gemini-embedding-001"},{"id":"qwen/qwen3-embedding-8b"},{"id":"openai/gpt-oss-120b"}]}
class H(BaseHTTPRequestHandler):
    def log_message(self,*a): pass
    def do_GET(self):
        SEEN.append({"path":self.path,"auth":self.headers.get("Authorization"),"body":None})
        out=MODELS if self.path.endswith("/models") else {"models":[{"name":"qwen2.5:3b"},{"name":"llama3.2:3b"}]}
        self.send_response(200); self.send_header("Content-Type","application/json"); self.end_headers(); self.wfile.write(json.dumps(out).encode())
    def do_POST(self):
        body=json.loads(self.rfile.read(int(self.headers['Content-Length']))); SEEN.append({"path":self.path,"auth":self.headers.get("Authorization"),"body":body})
        if MODE["v"]=="401": self.send_response(401); self.end_headers(); self.wfile.write(b'{"error":"invalid api key"}'); return
        text="Sure! Here you go:\n```json\n"+json.dumps(REPLY)+"\n```\nHope that helps {not json}"
        if MODE["v"]=="think": text='<think>Hmm, maybe {"reply":"WRONG","spec":{"model":"rf"}} so let me decide.</think>\n'+json.dumps(REPLY)
        if MODE["v"]=="cutoff": text='<think>still thinking {"x": 1} and thinking'
        if self.path.endswith("/embeddings"): self.send_response(404); self.end_headers(); self.wfile.write(b"not found"); return
        out={"choices":[{"message":{"content":text}}]} if self.path.endswith("/chat/completions") else {"message":{"content":text}}
        self.send_response(200); self.send_header("Content-Type","application/json"); self.end_headers(); self.wfile.write(json.dumps(out).encode())
srv=HTTPServer(("127.0.0.1",0),H); port=srv.server_address[1]; threading.Thread(target=srv.serve_forever,daemon=True).start()
c=TestClient(app); ctx={"domain":"nlp","model":"tf_nlp","runs":[],"datasets":1}
chat=lambda m: c.post('/api/chat',json={"message":m,"context":ctx}).json()
# OpenAI-compatible server with a key
assert c.post('/api/assistant',json={"provider":"openai","base_url":f"http://127.0.0.1:{port}/v1","model":"test-model","api_key":"sk-test-123"}).status_code==200
assert "sk-test-123" not in c.get('/api/assistant').text and c.get('/api/assistant').json()['has_key']
r=chat("a tuned svm please"); q=SEEN[-1]
assert q['path']=='/v1/chat/completions' and q['auth']=='Bearer sk-test-123' and q['body']['model']=='test-model' and q['body']['temperature']==0
assert q['body']['messages'][-1]=={"role":"user","content":"a tuned svm please"} and q['body']['messages'][0]['role']=='system' and 'linear_svc' in q['body']['messages'][0]['content'] and 'Never claim a run has started' in q['body']['messages'][0]['content']
assert 'running' not in q['body']['messages'][2]['content'].lower().replace('press run now','')                      # the worked example no longer teaches "it is running"
assert r['reply']=="Set up a tuned SVM." and r['spec']=={"preprocess":["lowercase"],"features":["tfidf"],"model":"linear_svc","hpo":"grid","model_params":{"C":10.0},"run":True}      # fenced JSON with trailing text parses
# Ollama
assert c.post('/api/assistant',json={"provider":"ollama","base_url":f"http://127.0.0.1:{port}","model":"qwen2.5:3b"}).status_code==200
r=chat("a tuned svm please"); q=SEEN[-1]; assert q['path']=='/api/chat' and q['body']['format']=='json' and q['body']['stream'] is False and q['body']['model']=='qwen2.5:3b' and r['spec']['model']=='linear_svc'
# Qwen3-style reasoning blocks never leak into the answer
MODE["v"]="think"; assert c.post('/api/assistant',json={"provider":"openai","base_url":f"http://127.0.0.1:{port}/v1","model":"m"}).status_code==200
r=chat("a tuned svm please"); assert r['reply']=="Set up a tuned SVM." and r['spec']['model']=='linear_svc'                   # the JSON inside <think> is ignored
MODE["v"]="cutoff"; r=chat("random forest"); assert "returned no answer" in r['reply'] and r['spec']['model']=='rf'             # a cut-off thinking block falls back cleanly
MODE["v"]="ok"
# live model list: chat models only, Qwen and free first, flags from provider pricing; the saved key goes only to the address it was saved for
m=c.post('/api/assistant/models',json={}).json(); ids=[x['id'] for x in m['chat']]
assert ids==['qwen/qwen3.8-27b:free','qwen/qwen-paid','mistral/free-one','meta/llama-big','openai/gpt-oss-120b'],ids
assert [x['free'] for x in m['chat']]==[True,False,True,False,False] and [x['qwen'] for x in m['chat']]==[True,True,False,False,False]
assert [x['id'] for x in m['embedding']]==['qwen/qwen3-embedding-8b','gemini-embedding-001'] and SEEN[-1]['path']=='/v1/models' and SEEN[-1]['auth']=='Bearer sk-test-123'
c.post('/api/assistant/models',json={"base_url":f"http://127.0.0.1:{port}/other/v1"}); assert SEEN[-1]['auth'] is None                    # different address: saved key is NOT sent
c.post('/api/assistant/models',json={"base_url":f"http://127.0.0.1:{port}/other/v1","api_key":"typed-key"}); assert SEEN[-1]['auth']=='Bearer typed-key'
o=c.post('/api/assistant/models',json={"provider":"ollama","base_url":f"http://127.0.0.1:{port}"}).json(); assert [x['id'] for x in o['chat']]==['qwen2.5:3b','llama3.2:3b'] and all(x['free'] for x in o['chat']) and SEEN[-1]['path']=='/api/tags'     # local models are free
assert c.post('/api/assistant/models',json={"provider":"rules"}).status_code==400 and c.post('/api/assistant/models',json={"base_url":"ftp://x"}).status_code==400
# RAG: a provider without embeddings gives an actionable message
c.post('/api/rag/docs',files={'file':('d.txt',b"The Eiffel tower is in Paris. "*20)})
e=c.post('/api/rag/ask',json={"question":"where","embed":"api","embed_model":"x"}); assert e.status_code==400 and "no embeddings endpoint" in e.json()['detail'] and "Gemini" in e.json()['detail']
# errors fall back to built-in mode with a readable message
MODE["v"]="401"; assert c.post('/api/assistant',json={"provider":"openai","base_url":f"http://127.0.0.1:{port}/v1","model":"m"}).status_code==200
r=chat("random forest with 300 trees"); assert "Assistant model error: HTTP 401" in r['reply'] and "invalid api key" in r['reply'] and r['spec']['model']=='rf' and r['spec']['model_params']=={'n_estimators':'300'}
srv.shutdown(); srv.server_close(); r=chat("lowercase and tf-idf"); assert "cannot reach" in r['reply'] and r['spec']['features']==['tfidf']                  # server gone
assert c.post('/api/assistant',json={"provider":"rules"}).status_code==200 and chat("lowercase")['spec']=={'preprocess':['lowercase']}
print("ASSISTANT HTTP TEST PASSED")
