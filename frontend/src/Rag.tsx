import {useEffect,useState} from 'react'
import {api,post} from './api'
import {useStore} from './store'

const Step=({title,color,children}:any)=><><div className="card !p-0 w-full max-w-2xl mx-auto shadow-md"><div className="text-xs text-white px-3 py-1 rounded-t-lg" style={{background:color}}>{title}</div><div className="p-3">{children}</div></div><div className="w-px h-4 bg-muted mx-auto"/></>
const Num=({label,v,set,min,max}:any)=><label className="block text-sm">{label}: <b>{v}</b><input type="range" className="w-full" min={min} max={max} value={v} onChange={e=>set(+e.target.value)}/></label>

export default function Rag(){
  const project=useStore(s=>s.project);const [docs,setDocs]=useState<any[]>([]),[runs,setRuns]=useState<any[]>([]),[c,setC]=useState({size:200,overlap:40,k:4,embed:'tfidf',embed_model:'text-embedding-3-small'})
  const [emb,setEmb]=useState<string[]>([]),[q,setQ]=useState(''),[out,setOut]=useState<any>(null),[tests,setTests]=useState(''),[msg,setMsg]=useState(''),[busy,setBusy]=useState(false)
  const qs='?project='+project,load=()=>{api('rag/docs'+qs).then(setDocs);api('rag/runs'+qs).then(setRuns)}
  useEffect(()=>{load();setOut(null)},[project])
  useEffect(()=>{if(c.embed==='api')post('assistant/models',{}).then((r:any)=>setEmb(r.embedding.map((m:any)=>m.id))).catch(()=>setEmb([]))},[c.embed])
  const act=async(f:()=>Promise<void>)=>{setBusy(true);setMsg('');try{await f()}catch(e:any){setMsg(e.message)}setBusy(false)}
  const upload=(files:FileList|null)=>act(async()=>{for(const f of Array.from(files||[])){const fd=new FormData();fd.append('file',f);await api('rag/docs'+qs,{method:'POST',body:fd})}load()})
  const set=(k:string)=>(v:any)=>setC(x=>({...x,[k]:v})),body={...c,project}
  return <div className="h-full overflow-auto p-4">
    <Step title="1. Documents" color="#047857"><input type="file" multiple accept=".pdf,.txt,.md,.csv,.json,.jsonl" aria-label="Add documents" onChange={e=>{upload(e.target.files);e.target.value=''}}/>
      {docs.map(d=><div key={d.name} className="flex justify-between text-sm border-b border-line py-1"><span>{d.name}</span><button className="text-danger" onClick={()=>act(async()=>{await api(`rag/docs/${encodeURIComponent(d.name)}${qs}`,{method:'DELETE'});load()})}>Remove</button></div>)}</Step>
    <Step title="2. Chunking" color="#0369a1"><Num label="Words per chunk" v={c.size} set={set('size')} min={50} max={800}/><Num label="Overlapping words" v={c.overlap} set={set('overlap')} min={0} max={200}/></Step>
    <Step title="3. Embeddings" color="#b45309"><select className="inp" aria-label="Embedding type" value={c.embed} onChange={e=>set('embed')(e.target.value)}><option value="tfidf">TF-IDF (local, keyword matching, no download)</option><option value="api">API embeddings (sends documents to your provider, may cost money)</option></select>
      {c.embed==='api'&&<><input className="inp mt-2" aria-label="Embedding model" list="emb" value={c.embed_model} onChange={e=>set('embed_model')(e.target.value)}/><datalist id="emb">{[...emb,'gemini-embedding-001','text-embedding-3-small'].map(m=><option key={m} value={m}/>)}</datalist><p className="text-xs text-muted mt-1">Uses the provider chosen in Settings &gt; Assistant. Embeddings work with Google Gemini (gemini-embedding-001, free tier), Unsloth Studio, OpenAI and similar; Groq has none. Suggestions come from your provider when it lists embedding models.</p></>}</Step>
    <Step title="4. Retrieval" color="#6d28d9"><Num label="Passages retrieved (top k)" v={c.k} set={set('k')} min={1} max={12}/></Step>
    <Step title="5. Ask" color="#a21caf"><p className="text-xs text-muted mb-2">Answers are written by the model chosen in Settings &gt; Assistant (free cloud options there need only a free key). Without one you get the matching passages only.</p><div className="flex gap-2"><input className="inp" placeholder="Ask about your documents" value={q} onChange={e=>setQ(e.target.value)}/><button className="btn btn-p" disabled={busy||!q.trim()} onClick={()=>act(async()=>setOut(await post('rag/ask',{...body,question:q})))}>Ask</button></div>
      {out&&<><p className="text-sm mt-2 whitespace-pre-wrap">{out.answer??'Passages only. Choose a model in Settings > Assistant to generate answers.'}</p>{out.passages.map((p:any,i:number)=><details key={i} className="text-xs mt-1"><summary>[{i+1}] {p.doc}, score {p.score}</summary><p className="bg-sunk p-2 rounded">{p.text}</p></details>)}</>}</Step>
    <Step title="6. Evaluate retrieval" color="#be123c"><textarea className="inp" rows={4} aria-label="Test questions" placeholder="One per line: question | text the right passage contains" value={tests} onChange={e=>setTests(e.target.value)}/><button className="btn btn-p mt-2" disabled={busy||!tests.includes('|')} onClick={()=>act(async()=>{await post('rag/evaluate',{...body,tests});load()})}>Evaluate these settings</button>
      {runs.length>0&&<table className="w-full text-sm mt-2"><thead className="text-muted text-left"><tr><th>Chunk/overlap</th><th>Embeddings</th><th>k</th><th>Tests</th><th>Hit rate</th><th>MRR</th></tr></thead><tbody>{runs.map(r=><tr key={r.id} className="border-t border-line" title={r.rows.filter((x:any)=>!x.rank).map((x:any)=>'Missed: '+x.question).join('\n')}><td>{r.config.size}/{r.config.overlap}</td><td>{r.config.embed}</td><td>{r.config.k}</td><td>{r.n}</td><td>{r.hit_rate.toFixed(2)}</td><td>{r.mrr.toFixed(2)}</td></tr>)}</tbody></table>}</Step>
    <div role="alert" className="text-danger text-sm text-center">{msg}</div></div>}
