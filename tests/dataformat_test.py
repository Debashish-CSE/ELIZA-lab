"""python tests/dataformat_test.py"""
import os,sys,tempfile,io,zipfile,pickle; os.environ['AIRS_DATA']=tempfile.mkdtemp(); os.environ['ELIZA_TESTING']='1'; sys.path.insert(0,os.path.join(os.path.dirname(__file__),'..'))
import numpy as np; from PIL import Image
from backend import engine as E
def img(v,gray=False): b=io.BytesIO(); Image.fromarray(np.full((20,28) if gray else (24,24,3),v,np.uint8)).save(b,'PNG'); return b.getvalue()
z=io.BytesIO()
with zipfile.ZipFile(z,'w') as f:
    for k in range(6): f.writestr(f'a/{k}.png',img(10+k)); f.writestr(f'b/{k}.png',img(200-k,True))
t=E.build_ds("tabular","t","train","t.csv",("a,b,label\\n"+"\\n".join(f"{i},{i*2.5},{'x' if i%2 else 'y'}" for i in range(20))).encode().replace(b"\\n",b"\n"))
n=E.build_ds("nlp","n","train","n.csv",b"text,label\n"+"\n".join(f"héllo wörld {i} \U0001F600 and some words,{i%2}" for i in range(30)).encode("utf-8"))
c=E.build_ds("cv","c","train","c.zip",z.getvalue())
for d in (t,n,c):
    i=d["id"]; assert (E.DS_DIR/f"{i}.npz").exists() and not (E.DS_DIR/f"{i}.pkl").exists()
    with np.load(E.DS_DIR/f"{i}.npz",allow_pickle=False) as zz: assert zz.files                      # nothing needs pickle to open
    back=E.load_ds(i); assert back["hash"]==d["hash"]==E.dhash(back["X"],back["y"]),i; assert back["meta"]["n"]==len(back["y"])
assert E.load_ds(n["id"])["X"][3].startswith("héllo wörld 3 \U0001F600")
cb=E.load_ds(c["id"])["X"]; assert {x.shape for x in cb}=={(24,24,3),(20,28,3)} and all(np.array_equal(p,q) for p,q in zip(cb,c["X"]))
# legacy .pkl files are converted on first use and the pickle is removed
old=dict(E.load_ds(n["id"])); old["id"]="deadbeef"; (E.DS_DIR/"deadbeef.pkl").write_bytes(pickle.dumps(old))
assert E.load_ds("deadbeef")["name"]=="n" and (E.DS_DIR/"deadbeef.npz").exists() and not (E.DS_DIR/"deadbeef.pkl").exists()
assert any(r["id"]=="deadbeef" for r in E.list_ds()) or "deadbeef" in E._idx_read()
print("DATAFORMAT TEST PASSED")
