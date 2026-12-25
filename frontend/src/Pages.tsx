import {useEffect,useRef,useState} from 'react'
import {BarChart,Bar,XAxis,YAxis,Tooltip,Legend,LineChart,Line,CartesianGrid,ResponsiveContainer,ErrorBar} from 'recharts'
import {Send,Upload,Copy,FileText} from 'lucide-react'
import {useStore} from './store'
import {api,post,BASE} from './api'
import {FolderImport} from './Projects'
import Capsules from './Capsule'
import Explore from './Explore'
import Advisor from './Advisor'

export function Datasets(){
  const {domain,datasets,loadDatasets}=useStore();const [f,setF]=useState<File|null>(null),[role,setRole]=useState('train'),[c1,setC1]=useState(''),[c2,setC2]=useState(''),[ms,setMs]=useState('128'),[note,setNote]=useState(''),[meta,setMeta]=useState<any>(null),[err,setErr]=useState('')
  const hint:any={nlp:'CSV / JSON / JSONL with a text column and a label column',cv:'ZIP of class folders (cat/1.png, dog/2.png …)',tabular:'CSV of numeric features; label = last column unless named'}
  const up=async()=>{if(!f)return;setErr('');const fd=new FormData();fd.append('file',f);fd.append('domain',domain);fd.append('role',role);fd.append('col1',c1);fd.append('col2',c2);fd.append('max_side',ms)
    const r=await fetch(`${BASE}/api/datasets`,{method:'POST',body:fd});const j=await r.json();if(!r.ok)return setErr(j.detail);setMeta(j.meta);setNote(j.deduplicated?'An identical dataset was already registered - reusing it (keeps experiments comparable).':'');loadDatasets()}
  const demo=async()=>{const j=await post('datasets/demo/'+domain);setMeta(j.meta);loadDatasets()}
  const L=datasets.filter(d=>d.domain===domain),mx=meta?Math.max(...(Object.values(meta.classes) as number[])):1
  return <div className="p-4 grid grid-cols-2 gap-4 content-start overflow-auto h-full">
    <div className="card" data-tour="dataset-add"><b>Add dataset</b><p className="text-xs text-muted">{hint[domain]}</p>
      <input type="file" aria-label="Dataset file" className="mt-2 text-sm" onChange={e=>setF(e.target.files?.[0]||null)}/>
      <div className="grid grid-cols-3 gap-2 mt-2"><select className="inp" aria-label="Dataset role" value={role} onChange={e=>setRole(e.target.value)}><option>train</option><option>test</option><option>validation</option></select>
        {domain==='nlp'&&<input className="inp" aria-label="Text column" placeholder="text column" value={c1} onChange={e=>setC1(e.target.value)}/>}<input className="inp" aria-label="Label column" placeholder="label column" value={c2} onChange={e=>setC2(e.target.value)}/></div>
      <div className="flex gap-2 mt-3">{domain==='cv'&&<input className="inp" aria-label="Maximum image side in pixels" title="Longest image side in pixels (larger = more detail, more memory; 224 suits ViT)" placeholder="max side px" value={ms} onChange={e=>setMs(e.target.value)}/>}
      <button className="btn btn-p" onClick={up}><Upload size={14}/>Upload</button><button className="btn" onClick={demo}>Use demo data</button></div>
      {err&&<div className="text-danger mt-2">{err}</div>}{note&&<div className="text-warn text-sm mt-2">{note}</div>}
      <div className="mt-4"><b>Registered datasets</b>{L.map(d=><div key={d.id} className="text-sm py-1 border-b border-line flex justify-between"><span>{d.name}</span><span className="text-muted">{d.role} · n={d.n} · {d.id} · <a className="underline" href={`${BASE}/api/datasets/${d.id}/export`} download>Export</a></span></div>)}{!L.length&&<div className="text-muted text-sm">none for this domain</div>}
      <label className="btn mt-2 cursor-pointer">Import dataset file (.npz)<input type="file" accept=".npz" className="sr-only" onChange={async e=>{const f=e.target.files?.[0];e.target.value='';if(!f)return;try{const fd=new FormData();fd.append('file',f);const r=await api('datasets/import',{method:'POST',body:fd});setNote(r.deduplicated?`Already registered as ${r.id}.`:`Imported ${r.name}.`);loadDatasets()}catch(x:any){setErr(x.message)}}}/></label></div></div>
    <div className="card"><b>Inspection</b>{!meta?<p className="text-muted text-sm">Upload or load demo data to see class balance, text length statistics and warnings.</p>:<>
      <pre className="text-xs bg-sunk p-2 rounded my-2 overflow-auto">{JSON.stringify({...meta,classes:undefined,warnings:undefined},null,1)}</pre>
      {Object.entries(meta.classes).map(([k,v]:any)=><div key={k} className="flex items-center gap-2 text-sm"><span className="w-24 truncate">{k}</span><div className="flex-1 bg-panel2 rounded h-3"><div className="bg-solid h-3 rounded" style={{width:v/mx*100+'%'}}/></div>{v}</div>)}
      {meta.warnings.map((w:string)=><div key={w} className="text-warn text-sm mt-1">⚠ {w}</div>)}</>}</div><Explore/><FolderImport onDone={loadDatasets}/></div>}

const f3=(x:any)=>x==null?'—':Number(x).toFixed(3)
const pm=(res:any,k:string)=>res[k]==null?'—':f3(res[k])+(res.std?` ± ${f3(res.std[k])}`:'')
const pipe=(r:any)=>[...(r.spec.preprocess||[]),...(r.spec.features||[])].map((s:any)=>s.name).join(' → ')||'end-to-end'
const proto=(r:any)=>{const p=r.spec.protocol||{type:'holdout'};return p.type==='kfold'?`${p.k}-fold CV`:p.type==='seeds'?`${p.n_seeds} seeds`:'hold-out'}
const METRICS:[string,string,string][]=[['accuracy','Accuracy',''],['balanced_accuracy','Balanced acc.',''],['f1','Macro-F1','95% CI'],['precision','Precision (macro)',''],['recall','Recall (macro)',''],['mcc','MCC','Matthews corr.'],['kappa','Cohen κ',''],['roc_auc','ROC-AUC (OvR)',''],['ece','ECE','calibration, lower is better'],['brier','Brier','lower is better']]

function RunDetail({run,onNote}:{run:any;onNote:(t:string)=>void}){
  const {loadSpec}=useStore();const x=run.result,mx=Math.max(1,...x.confusion.flat()),[note,setNote]=useState(run.note||''),an=run.analysis
  useEffect(()=>setNote(run.note||''),[run.id])
  const tf=run.top_features
  return <div className="card space-y-4">
    <div className="flex flex-wrap justify-between gap-2"><div><b>Run {run.id}</b> <span className="text-muted text-xs">{run.spec.domain} · {proto(run)} · seed {run.spec.seed??42}{run.spec.analysis&&run.spec.analysis!=='none'?` · ${run.spec.analysis}`:''}</span></div>
      <div className="flex flex-wrap gap-2"><button className="btn" onClick={()=>loadSpec(run.spec)}><Copy size={13}/>Open in workflow</button>
        <a className="btn" href={`${BASE}/api/notebook?ids=${run.id}`} download>Notebook</a><a className="btn" href={`${BASE}/api/runs/${run.id}/report`} target="_blank"><FileText size={13}/>Report</a>
        {run.has_features&&<><a className="btn" href={`${BASE}/api/runs/${run.id}/featuremap`}>Feature map</a><a className="btn" href={`${BASE}/api/runs/${run.id}/features`}>Features</a></>}</div></div>
    {(run.warnings||[]).map((w:string)=><div key={w} className="text-warn text-sm">⚠ {w}</div>)}
    <div className="grid grid-cols-2 md:grid-cols-5 gap-2">{METRICS.filter(([k])=>x[k]!=null).map(([k,l,h])=><div key={k} className="rounded-md bg-panel2 px-3 py-2"><div className="text-xs text-muted" title={h}>{l}</div><div className="font-semibold">{pm(x,k)}</div>
      {x.ci95?.[k]&&<div className="text-[10px] text-muted">95% CI [{f3(x.ci95[k][0])}, {f3(x.ci95[k][1])}]</div>}</div>)}</div>
    <div className="text-xs text-muted">test items {x.n_test}{x.n_splits?` · ${x.n_splits} splits`:''} · train n={run.n_train} · fit time {run.train_seconds}s · wall {run.duration_s}s{run.peak_mem_mb!=null?` · memory peak ${run.peak_mem_mb} MB`:''}{run.gpu_peak_mb!=null?` · GPU peak ${run.gpu_peak_mb} MB`:''}</div>
    {an&&an.type==='ablation'&&<div><b className="text-sm">Ablation: change in macro-F1 when a component is removed</b><div className="h-64"><ResponsiveContainer><BarChart data={an.rows} layout="vertical" margin={{left:120}}><CartesianGrid stroke="var(--line)"/><XAxis type="number" stroke="var(--muted)"/><YAxis type="category" dataKey="variant" stroke="var(--muted)" width={130}/><Tooltip contentStyle={{background:'var(--panel)',border:'1px solid var(--line)'}}/><Bar dataKey="delta_f1" fill="#6366f1"/></BarChart></ResponsiveContainer></div>
      <table className="w-full text-sm"><thead className="text-muted text-left"><tr><th>Variant</th><th>F1</th><th>Δ F1</th><th>95% CI of drop</th><th>p</th></tr></thead><tbody>{an.rows.map((r:any)=><tr key={r.variant} className="border-t border-line"><td>{r.variant}</td><td>{f3(r.f1)}{r.std?` ± ${f3(r.std)}`:''}</td><td>{f3(r.delta_f1)}</td><td>{r.ci95_drop?`[${f3(r.ci95_drop[0])}, ${f3(r.ci95_drop[1])}]`:'—'}</td><td>{r.p==null?'—':f3(r.p)}</td></tr>)}</tbody></table></div>}
    {an&&an.type==='learning_curve'&&<div><b className="text-sm">Learning curve (macro-F1 vs training samples)</b><div className="h-64"><ResponsiveContainer><LineChart data={an.rows}><CartesianGrid stroke="var(--line)"/><XAxis dataKey="n_train" stroke="var(--muted)"/><YAxis domain={[0,1]} stroke="var(--muted)"/><Tooltip contentStyle={{background:'var(--panel)',border:'1px solid var(--line)'}}/><Line dataKey="f1" stroke="#6366f1" strokeWidth={2}><ErrorBar dataKey="std" stroke="#6366f1"/></Line></LineChart></ResponsiveContainer></div>
      <p className="text-xs text-muted">A curve still rising at 100% suggests more data would help; a flat curve points to model or feature limits.</p></div>}
    <div className="grid md:grid-cols-2 gap-4"><div><b className="text-sm">Confusion matrix{x.n_splits?' (summed over splits)':''}</b>
      <table className="text-sm my-2"><thead><tr><th className="pr-3 text-left text-muted">true \ pred</th>{x.labels.map((l:string)=><th key={l} className="px-3">{l}</th>)}</tr></thead><tbody>{x.confusion.map((row:number[],i:number)=><tr key={i}><th className="pr-3 text-left">{x.labels[i]}</th>{row.map((v,j)=><td key={j} className="text-center px-3 py-1" style={{background:`rgba(99,102,241,${(v/mx*.75).toFixed(2)})`}}>{v}</td>)}</tr>)}</tbody></table></div>
      <div><b className="text-sm">Per-class</b><table className="w-full text-sm mt-2"><thead className="text-muted text-left"><tr><th>Class</th><th>P</th><th>R</th><th>F1</th><th>n</th></tr></thead><tbody>{x.per_class.map((c:any)=><tr key={c.label} className="border-t border-line"><td>{c.label}</td><td>{f3(c.precision)}</td><td>{f3(c.recall)}</td><td>{f3(c.f1)}</td><td>{c.support}</td></tr>)}</tbody></table></div></div>
    {x.reliability&&<div><b className="text-sm">Reliability (confidence vs accuracy per bin)</b><div className="h-52"><ResponsiveContainer><LineChart data={x.reliability.map((p:number[])=>({conf:+p[0].toFixed(2),acc:+p[1].toFixed(3),ideal:+p[0].toFixed(2)}))}><CartesianGrid stroke="var(--line)"/><XAxis dataKey="conf" stroke="var(--muted)" domain={[0,1]} type="number"/><YAxis domain={[0,1]} stroke="var(--muted)"/><Tooltip contentStyle={{background:'var(--panel)',border:'1px solid var(--line)'}}/><Line dataKey="ideal" stroke="var(--muted)" strokeDasharray="4 4" dot={false}/><Line dataKey="acc" stroke="#14b8a6" strokeWidth={2}/></LineChart></ResponsiveContainer></div></div>}
    {run.history?.length>0&&<div className="h-56"><ResponsiveContainer><LineChart data={run.history}><CartesianGrid stroke="var(--line)"/><XAxis dataKey="epoch" stroke="var(--muted)"/><YAxis stroke="var(--muted)"/><Tooltip contentStyle={{background:'var(--panel)',border:'1px solid var(--line)'}}/><Legend/><Line dataKey="train_loss" stroke="#f472b6"/><Line dataKey="val_f1" stroke="#14b8a6"/></LineChart></ResponsiveContainer></div>}
    {run.hpo&&<div className="text-sm"><b>Best parameters</b> <code>{JSON.stringify(run.hpo.best_params)}</code> (score {f3(run.hpo.best_cv_f1)})<table className="mt-1"><tbody>{run.hpo.top.map((t:any,i:number)=><tr key={i}><td className="pr-4 font-mono text-xs">{JSON.stringify(t.params)}</td><td>{f3(t.f1)}</td></tr>)}</tbody></table></div>}
    {tf&&<div><b className="text-sm">Most influential features</b>{tf.kind==='coef'?<div className="grid md:grid-cols-2 gap-3 mt-1">{Object.entries(tf.by_class).slice(0,4).map(([c,v]:any)=><div key={c} className="text-xs"><div className="text-muted mb-1">class “{c}”</div><div className="flex flex-wrap gap-1">{v.pos.slice(0,10).map((p:any)=><span key={p[0]} className="px-1.5 py-0.5 rounded bg-accentSoft" title={p[1]}>{p[0]}</span>)}</div><div className="flex flex-wrap gap-1 mt-1">{v.neg.slice(0,8).map((p:any)=><span key={p[0]} className="px-1.5 py-0.5 rounded bg-panel2 text-muted" title={p[1]}>{p[0]}</span>)}</div></div>)}</div>
      :<div className="flex flex-wrap gap-1 mt-1 text-xs">{tf.top.map((p:any)=><span key={p[0]} className="px-1.5 py-0.5 rounded bg-accentSoft" title={p[1]}>{p[0]}</span>)}</div>}</div>}
    {run.errors?.length>0&&<details><summary className="cursor-pointer text-sm"><b>Error analysis</b> <span className="text-muted">({run.errors.length} most confident mistakes)</span></summary><table className="w-full text-xs mt-2"><thead className="text-muted text-left"><tr><th>#</th><th>true</th><th>pred</th><th>conf</th><th>text</th></tr></thead><tbody>{run.errors.map((e:any)=><tr key={e.index} className="border-t border-line"><td>{e.index}</td><td>{e.true}</td><td className="text-danger">{e.pred}</td><td>{e.confidence??'—'}</td><td className="max-w-[520px] truncate" title={e.text}>{e.text}</td></tr>)}</tbody></table></details>}
    <div><b className="text-sm">Lab notes</b><textarea aria-label="Lab notes" className="inp mt-1" rows={3} value={note} onChange={e=>setNote(e.target.value)} placeholder="Hypotheses, observations… included in the report"/><button className="btn mt-1" onClick={()=>onNote(note)}>Save note</button></div>
    <details><summary className="cursor-pointer text-sm text-muted">Environment &amp; log</summary><pre className="text-xs bg-sunk p-2 rounded mt-1 overflow-auto max-h-48">{JSON.stringify(run.env,null,1)}{'\n\n'}{(run.log||[]).join('\n')}</pre></details></div>}

export function Experiments(){
  const {runs,loadRuns,runLimit,moreRuns}=useStore();const [sel,setSel]=useState<string[]>([]),[cur,setCur]=useState<any>(null),[cmp,setCmp]=useState<any>(null),[tex,setTex]=useState('')
  useEffect(()=>{loadRuns()},[])
  const ok=runs.filter(r=>r.result),open=async(id:string)=>setCur(await api('runs/'+id))
  const data=ok.filter(r=>sel.includes(r.id)).map(r=>({name:r.id+' · '+r.spec.model.name,F1:+r.result.f1.toFixed(4),Accuracy:+r.result.accuracy.toFixed(4),std:r.result.std?.f1||0}))
  const ids=sel.join(','),latex=async()=>{const r=await fetch(`${BASE}/api/export/latex?ids=${ids}`);setTex(await r.text())}
  const bad=runs.filter(r=>!r.result&&r.status!=='cancelled'||r.status==='cancelled'),rerun=async(id:string,resume=false)=>{await post(`runs/${id}/rerun`,{resume});loadRuns()}
  return <div className="p-4 overflow-auto h-full space-y-4">
    {bad.length>0&&<div className="card"><b>Not finished ({bad.length})</b> <span className="text-xs text-muted">failed, cancelled, interrupted or still running</span>
      {[...bad].reverse().map(r=><div key={r.id} className="flex flex-wrap items-center gap-2 border-t border-line mt-2 pt-2 text-sm"><b>{r.id}</b><span>{r.spec.model.name}</span><span className={r.status==='error'||r.status==='interrupted'?'text-danger':'text-muted'}>{r.status}</span><span className="text-xs text-muted mr-auto truncate max-w-[50%]" title={r.error}>{r.error}</span>
        {r.resumable&&<button className="btn btn-p" onClick={()=>rerun(r.id,true)} title="Continue from the last finished epoch">Resume</button>}<button className="btn" disabled={r.status==='running'||r.status==='queued'} onClick={()=>rerun(r.id)} title="Start again from the beginning">Re-run</button></div>)}</div>}
    <div className="card" data-tour="history"><div className="flex flex-wrap justify-between gap-2"><div><b>Experiment history</b>{runs.length>=runLimit&&<button className="btn ml-2" onClick={moreRuns} title="The list shows the most recently used runs first">Showing the latest {runLimit}: show 300 more</button>} <span className="text-xs text-muted">tick runs to compare / export (none ticked = all)</span></div>
      <div className="flex flex-wrap gap-2"><button className="btn" disabled={sel.length!==2} title="Paired significance test between two ticked runs" onClick={async()=>setCmp(await api(`compare?a=${sel[0]}&b=${sel[1]}`))}>Significance test</button>
        <button className="btn" onClick={latex}>LaTeX table</button><a className="btn" href={`${BASE}/api/export/csv?ids=${ids}`} download>CSV</a>
        <a className="btn" href={`${BASE}/api/capsule?ids=${ids||ok.map(r=>r.id).join(',')}`} download title="Specs, seeds, results, environment and dataset fingerprints in one zip">Export capsule</a>
        <a className="btn btn-p" href={`${BASE}/api/notebook?ids=${ids}`} download title="A self-contained, runnable notebook of the whole research">Export research notebook (.ipynb)</a></div></div>
      <table className="w-full text-sm mt-2"><thead className="text-muted text-left"><tr><th><span className="sr-only">Select</span></th><th>Run</th><th>Domain</th><th>Pipeline</th><th>Protocol</th><th>Acc</th><th>Macro-F1</th><th>MCC</th><th>Time</th></tr></thead><tbody>
      {[...ok].reverse().map(r=><tr key={r.id} className={'border-t border-line cursor-pointer '+(cur?.id===r.id?'bg-panel2':'')} onClick={()=>open(r.id)}>
        <td onClick={e=>e.stopPropagation()}><input type="checkbox" aria-label={`Select run ${r.id}`} checked={sel.includes(r.id)} onChange={e=>setSel(e.target.checked?[...sel,r.id]:sel.filter(x=>x!==r.id))}/></td><td>{r.id}</td><td>{r.spec.domain}</td>
        <td className="max-w-[360px] truncate" title={pipe(r)}>{pipe(r)} ⇒ {r.spec.model.name}{r.spec.hpo?.method&&r.spec.hpo.method!=='none'?` (${r.spec.hpo.method})`:''}</td><td>{proto(r)}</td><td>{pm(r.result,'accuracy')}</td><td>{pm(r.result,'f1')}</td><td>{f3(r.result.mcc)}</td><td>{r.train_seconds}s</td></tr>)}</tbody></table>
      {!ok.length&&<p className="text-muted text-sm mt-2">No finished runs yet.</p>}</div>
    {cmp&&<div className="card text-sm"><div className="flex justify-between"><b>Significance: {cmp.a} vs {cmp.b}</b><button className="btn" onClick={()=>setCmp(null)}>×</button></div>{cmp.note&&<p className="text-warn">{cmp.note}</p>}
      {cmp.paired_predictions&&<p className="mt-1">Paired bootstrap ΔF1 = <b>{f3(cmp.paired_predictions.delta_f1)}</b> (95% CI [{f3(cmp.paired_predictions.ci95[0])}, {f3(cmp.paired_predictions.ci95[1])}], p = {f3(cmp.paired_predictions.p_bootstrap)}) · McNemar p = {f3(cmp.paired_predictions.mcnemar.p)} ({cmp.paired_predictions.mcnemar.a_only_correct} vs {cmp.paired_predictions.mcnemar.b_only_correct} discordant)</p>}
      {cmp.per_split&&<p className="mt-1">Across {cmp.per_split.n} matched splits: mean ΔF1 {f3(cmp.per_split.mean_diff)}, paired t-test p = {f3(cmp.per_split.t_p)}, Wilcoxon p = {f3(cmp.per_split.wilcoxon_p)}</p>}
      <p className="text-xs text-muted mt-1">p &lt; 0.05 suggests the difference is unlikely to be chance. Correct for multiple comparisons if you test many pairs.</p></div>}
    {tex&&<div className="card"><div className="flex justify-between"><b>LaTeX table</b><div className="flex gap-2"><button className="btn" onClick={()=>navigator.clipboard.writeText(tex)}>Copy</button><button className="btn" onClick={()=>setTex('')}>×</button></div></div><pre className="text-xs bg-sunk p-2 rounded mt-2 overflow-auto">{tex}</pre></div>}
    {data.length>0&&<div className="card h-72"><ResponsiveContainer><BarChart data={data}><CartesianGrid stroke="var(--line)"/><XAxis dataKey="name" stroke="var(--muted)"/><YAxis domain={[0,1]} stroke="var(--muted)"/><Tooltip contentStyle={{background:'var(--panel)',border:'1px solid var(--line)'}}/><Legend/><Bar dataKey="F1" fill="#6366f1"><ErrorBar dataKey="std" stroke="var(--fg)" width={4}/></Bar><Bar dataKey="Accuracy" fill="#14b8a6"/></BarChart></ResponsiveContainer></div>}
    {cur?.result&&<Advisor id={cur.id}/>}
    {cur?.result&&<RunDetail run={cur} onNote={async t=>{await post(`runs/${cur.id}/note`,{note:t});open(cur.id)}}/>}
    <Capsules/></div>}

const OAI=(label:string,base_url:string,model:string,hint:string)=>({label,provider:'openai',model,base_url,hint})
const PRESETS:any={
  rules:{label:'Basic (keyword parser) - no setup',provider:'rules',model:'',base_url:'',hint:'Works instantly and offline. Understands tool names, e.g. "lowercase, tf-idf, svm with C=10, grid search, run".'},
  groq:OAI('Groq: Qwen (free tier, free key, no download)','https://api.groq.com/openai/v1','qwen/qwen3.8-27b','Free key at console.groq.com. Free models change: at last check Qwen3.8 27B and openai/gpt-oss-120b were free (about 30 requests/minute). Older Llama models were retired, so press Refresh model list if a name stops working.'),
  openrouter_qwen:OAI('OpenRouter: free Qwen (free key, no download)','https://openrouter.ai/api/v1','qwen/qwen3.8-27b:free','Free key at openrouter.ai/keys. Free models are rate limited and come and go; press Refresh model list and pick one ending in :free (Qwen ones are listed first).'),
  openrouter_auto:OAI('OpenRouter: any free model (automatic)','https://openrouter.ai/api/v1','openrouter/free','OpenRouter picks a currently free model for each request. Convenient, but the model (and its answer quality) can differ between requests.'),
  gemini:OAI('Google Gemini (free tier, free key, no download)','https://generativelanguage.googleapis.com/v1beta/openai','gemini-flash-latest','Free key at aistudio.google.com. "gemini-flash-latest" always points at the current Flash model. Gemini also offers embeddings (gemini-embedding-001) for the RAG tab. On the free tier Google may use your prompts to improve its products outside some regions, so do not send private data.'),
  dashscope:OAI('Alibaba Cloud Model Studio: official Qwen API (key)','https://dashscope-intl.aliyuncs.com/compatible-mode/v1','qwen-plus','Qwen from its makers. Create a key in the Model Studio console; free trial quota may be offered to new accounts, so check the current terms. Press Refresh model list for exact model names.'),
  huggingface:OAI('Hugging Face Inference Providers (token)','https://router.huggingface.co/v1','Qwen/Qwen3-32B','Use a Hugging Face access token. Many open models including Qwen are served; free monthly credits may apply, check your account. Press Refresh model list for what is available.'),
  unsloth:OAI('Unsloth Studio (local, free, OpenAI-compatible)','http://localhost:8888/v1','default','Install Unsloth Studio or Unsloth Desktop, load a model, then create a key under Settings > API (it starts with sk-unsloth-). Models run on your computer after a one-time download. Unsloth also serves embeddings for the RAG tab.'),
  ollama:{label:'Ollama (free, local)',provider:'ollama',model:'qwen2.5:3b',base_url:'http://localhost:11434',hint:'Install Ollama from ollama.com, run:  ollama pull qwen2.5:3b  (larger models such as 7b are smarter).'},
  lmstudio:OAI('LM Studio (free, local server)','http://localhost:1234/v1','local-model','Start the local server in LM Studio and load any instruct model.'),
  builtin:{label:'Built-in local AI (free, offline, uses your GPU)',provider:'builtin',model:'Qwen/Qwen2.5-1.5B-Instruct',base_url:'',hint:'Downloads a small open model once from Hugging Face (1.5B ≈ 3 GB, 3B ≈ 6 GB), then runs fully on your machine. Needs the PyTorch engine installed.'}}
function AssistantSettings(){
  const [k,setK]=useState('rules'),[cfg,setCfg]=useState<any>({provider:'rules',model:'',base_url:''}),[key,setKey]=useState(''),[st,setSt]=useState<any>(null),[msg,setMsg]=useState(''),[ml,setMl]=useState<any>(null),[qonly,setQonly]=useState(false)
  const touched=useRef(false)
  const refresh=(force=false)=>api('assistant').then(a=>{setSt(a);if(touched.current&&!force)return;const ents=Object.entries(PRESETS),f=ents.find(([_,p]:any)=>p.provider===a.provider&&p.model===a.model&&(a.provider!=='openai'||p.base_url===a.base_url))||ents.find(([_,p]:any)=>p.provider===a.provider&&(a.provider!=='openai'||p.base_url===a.base_url));setK(f?f[0]:'rules');setCfg({provider:a.provider,model:a.model,base_url:a.base_url})})
  useEffect(()=>{refresh();const t=setInterval(()=>api('assistant').then(setSt),2500);return()=>clearInterval(t)},[])
  const pick=(v:string)=>{touched.current=true;setK(v);const p=PRESETS[v];setCfg({provider:p.provider,model:p.model,base_url:p.base_url})}
  const save=async()=>{setMsg('Saving…');await post('assistant',{...cfg,...(key?{api_key:key}:{})});setKey('');const t=await post('assistant/test');setMsg((t.ok?'✓ ':'⚠ ')+t.reply.slice(0,160));touched.current=false;refresh(true)}
  return <div className="card max-w-2xl mt-4"><b>Assistant and AI features (free options available)</b><p className="text-xs text-muted">This one setting powers the assistant, RAG answers, paper-to-flow and notebook reproduction. Cloud options need only a free key and download nothing; local options run on your computer.</p>
    <label className="lbl">Provider</label><select className="inp" aria-label="Provider" value={k} onChange={e=>pick(e.target.value)}>{Object.entries(PRESETS).map(([v,p]:any)=><option key={v} value={v}>{p.label}</option>)}</select>
    <p className="text-xs text-muted mt-1">{PRESETS[k].hint}</p>
    {cfg.provider!=='rules'&&<><label className="lbl">Model</label><input className="inp" aria-label="Assistant model" list="bm" value={cfg.model} onChange={e=>setCfg({...cfg,model:e.target.value})}/><datalist id="bm">{(ml?ml.chat.filter((m:any)=>!qonly||m.qwen).map((m:any)=>m.id):st?.builtin_models||[]).map((m:string)=><option key={m} value={m}/>)}</datalist>
      {(cfg.provider==='openai'||cfg.provider==='ollama')&&<div className="flex flex-wrap items-center gap-2 mt-1"><button className="btn" onClick={async()=>{setMsg('Asking the provider…');try{setMl(await post('assistant/models',{provider:cfg.provider,base_url:cfg.base_url,...(key?{api_key:key}:{})}));setMsg('')}catch(e:any){setMsg('⚠ '+e.message)}}}>Refresh model list</button>
        {ml&&<><span className="text-xs text-muted">{ml.chat.length} models, {ml.chat.filter((m:any)=>m.free).length} free, {ml.chat.filter((m:any)=>m.qwen).length} Qwen; type to filter above</span><label className="text-xs flex gap-1"><input type="checkbox" checked={qonly} onChange={e=>setQonly(e.target.checked)}/>Qwen only</label></>}</div>}</>}
    {cfg.provider==='openai'&&<><label className="lbl">API key {st?.has_key&&<span className="text-ok">(saved)</span>}</label><input className="inp" aria-label="API key" type="password" placeholder="paste your free key" value={key} onChange={e=>setKey(e.target.value)}/></>}
    <div className="flex items-center gap-3 mt-3"><button className="btn btn-p" onClick={save}>Save &amp; test</button><span className="text-xs">{msg}</span></div>
    {st&&st.provider==='builtin'&&<div className="text-xs mt-2 text-muted">Local model: <b>{st.state.state}</b> {st.state.msg}</div>}</div>}

function Environment(){
  const [e,setE]=useState<any>(null);useEffect(()=>{api('environment').then(setE)},[])
  return <div className="card mt-4"><div className="flex items-center gap-2"><b>Python packages</b><a className="btn ml-auto" href={`${BASE}/api/environment/lock`} download="eliza-lock.txt">Download lock file</a></div>
    {!e?<p className="text-sm text-muted">Checking…</p>:<>{e.advice&&<p role="alert" className="text-danger text-sm mt-1">{e.advice}</p>}{!e.problems&&<p className="text-ok text-sm mt-1">All required packages are installed.</p>}
    <details className="mt-2"><summary className="cursor-pointer text-sm">{e.packages.length} packages checked</summary><table className="w-full text-xs mt-1"><thead className="text-muted text-left"><tr><th>Package</th><th>Needed</th><th>Installed</th><th>Status</th></tr></thead><tbody>
      {e.packages.map((p:any)=><tr key={p.name} className="border-t border-line"><td>{p.name}</td><td>{p.required}</td><td>{p.installed||'—'}</td><td className={p.status==='ok'?'text-ok':'text-danger'}>{p.status}</td></tr>)}</tbody></table></details></>}</div>}
function Plugins(){
  const [list,setList]=useState<any[]>([]),[file,setFile]=useState<File|null>(null),[ok,setOk]=useState(false),[msg,setMsg]=useState('')
  const load=()=>api('plugins').then(setList),done=()=>{load();useStore.getState().refreshCatalog()}
  useEffect(()=>{load()},[])
  const install=async()=>{setMsg('');try{const fd=new FormData();fd.append('file',file!);fd.append('confirm','yes');await api('plugins',{method:'POST',body:fd});setFile(null);setOk(false);done()}catch(e:any){setMsg(e.message)}}
  return <div className="card mt-4"><b>Plugins</b><p className="text-xs text-muted">Add your own preprocessing, feature, augmentation or model steps as a Python file. <a className="underline" href={`${BASE}/api/plugins/template`} target="_blank" rel="noreferrer">See the template</a>. New steps appear in the workflow with an x_ prefix.</p>
    {list.map(p=><div key={p.file} className="flex gap-2 text-sm border-t border-line mt-2 pt-2"><span><b>{p.file}</b> <span className="text-xs text-muted">{p.error?'':p.steps.join(', ')}</span>{p.error&&<span className="text-danger text-xs"> failed: {p.error}</span>}</span><button className="ml-auto text-danger text-xs" onClick={async()=>{await api('plugins/'+p.file,{method:'DELETE'});done()}}>Remove</button></div>)}
    <div className="mt-3 border-t border-line pt-2"><input key={list.length} type="file" accept=".py" aria-label="Plugin file" onChange={e=>setFile(e.target.files?.[0]||null)}/>
      <label className="flex gap-2 text-sm text-warn mt-2"><input type="checkbox" checked={ok} onChange={e=>setOk(e.target.checked)}/>A plugin is code that runs with full access to this computer. I have read this file and trust it.</label>
      <button className="btn btn-p mt-2" disabled={!file||!ok} onClick={install}>Install plugin</button> <span role="alert" className="text-danger text-sm">{msg}</span></div></div>}
function Storage(){
  const [d,setD]=useState(''),[m,setM]=useState('');useEffect(()=>{api('storage').then(x=>setD(x.dir))},[])
  return <div className="card mt-4"><b>Where models and data are saved</b><p className="text-xs text-muted">Choose a folder on a drive with free space. Restart the app to apply. Existing files are not moved, and the Python engine itself stays where it was installed.</p>
    <input className="inp my-2" aria-label="Storage folder" value={d} onChange={e=>setD(e.target.value)}/><button className="btn btn-p" onClick={()=>post('storage',{dir:d}).then(()=>setM('Saved. Restart the app.')).catch(e=>setM(e.message))}>Save folder</button> <span className="text-sm">{m}</span></div>}
export function SettingsTab(){
  const [sys,setSys]=useState<any>(null);useEffect(()=>{api('system').then(setSys)},[])
  return <div className="p-4 max-w-2xl"><div className="card"><b>Compute environment</b>{!sys?<p className="text-sm text-muted">Checking hardware… the first check can take a few seconds while PyTorch loads.</p>:<div className="text-sm mt-2 space-y-1">
    <div>Python {sys.python} · {sys.os} · {sys.cpus} CPU threads</div><div>PyTorch: {sys.torch||'not installed'} {sys.cuda_version?`(CUDA ${sys.cuda_version})`:''}</div>
    {sys.cuda?sys.devices.map((d:any,i:number)=><div key={i} className="text-ok">⚡ GPU {i}: {d.name} — {d.free_gb}/{d.total_gb} GB free</div>):<div className="text-warn">No CUDA GPU detected{sys.mps?' (Apple MPS available)':''}: transformer training will run on CPU.</div>}
    {sys.note&&<div className="text-danger">{sys.note}</div>}</div>}
    <button className="btn mt-3" onClick={()=>{localStorage.removeItem('tour');localStorage.removeItem('gs');localStorage.removeItem('gs_results');localStorage.removeItem('gs_asked');useStore.setState({tour:true,tab:'workflow'})}}>Show welcome tour</button>
</div><AssistantSettings/><Storage/><Environment/><Plugins/></div>}

export function Models(){
  const {domain}=useStore();const [list,setList]=useState<any[]>([]),[sel,setSel]=useState(''),[text,setText]=useState(''),[col,setCol]=useState(''),[file,setFile]=useState<File|null>(null),[res,setRes]=useState<any[]>([]),[err,setErr]=useState(''),[busy,setBusy]=useState(false)
  const load=()=>api('models').then(l=>{setList(l);if(!sel&&l.length)setSel(l[l.length-1].id)});useEffect(()=>{load()},[])
  const m=list.find(x=>x.id===sel)
  const done=(j:any)=>{setRes(j.predictions);setErr('')}
  const guard=async(f:()=>Promise<any>)=>{setBusy(true);setErr('');try{done(await f())}catch(e:any){setErr(e.message);setRes([])}setBusy(false)}
  const predText=()=>guard(()=>post(`models/${sel}/predict`,{texts:text.split('\n').filter(t=>t.trim())}))
  const predFile=()=>guard(async()=>{const fd=new FormData();fd.append('file',file!);fd.append('col',col);const r=await fetch(`${BASE}/api/models/${sel}/predict_file`,{method:'POST',body:fd});const j=await r.json();if(!r.ok)throw new Error(j.detail);return j})
  const csv=()=>{const t='input,label,confidence\n'+res.map(r=>`"${String(r.name).replace(/"/g,'""')}",${r.label},${r.confidence??''}`).join('\n');const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([t],{type:'text/csv'}));a.download=`predictions_${sel}.csv`;a.click()}
  const hint:any={nlp:'CSV/JSON/JSONL with a text column',cv:'an image or a ZIP of images',tabular:'CSV of feature rows (same columns as training)'}
  return <div className="p-4 grid grid-cols-2 gap-4 overflow-auto h-full">
    <div className="card"><div className="flex justify-between"><b>Saved models</b><button className="btn" onClick={load}>Refresh</button></div>
      {!list.length&&<p className="text-muted text-sm mt-2">None yet. Tick “Save trained model for inference” in the Model node, then run an experiment.</p>}
      {list.map(x=><div key={x.id} onClick={()=>setSel(x.id)} className={'text-sm p-2 mt-1 rounded cursor-pointer border '+(sel===x.id?'border-accent bg-panel2':'border-line')}>
        <b>{x.name}</b> <span className="text-muted">· {x.domain} · {x.kind} · F1 {x.f1.toFixed(3)} · {x.id}</span><div className="text-xs text-muted">classes: {x.classes.join(', ')} · <a className="underline" href={`${BASE}/api/models/${x.id}/deploy`} download onClick={e=>e.stopPropagation()} title="Model, code, prediction server and Dockerfile in one zip">Deploy package</a></div></div>)}</div>
    <div className="card"><b>Predict on new data</b>{!m?<p className="text-muted text-sm mt-2">Select a model.</p>:<>
      {m.domain==='nlp'&&<><label className="lbl">Type texts (one per line)</label><textarea className="inp" aria-label="Texts to classify, one per line" rows={4} value={text} onChange={e=>setText(e.target.value)}/><button className="btn btn-p mt-2" disabled={busy||!text.trim()} onClick={predText}>Predict</button></>}
      <label className="lbl">Batch file: {hint[m.domain]}</label><input type="file" aria-label="Batch file" className="text-sm" onChange={e=>setFile(e.target.files?.[0]||null)}/>
      {m.domain!=='cv'&&<input className="inp mt-2" aria-label="Column name" placeholder={m.domain==='nlp'?'text column (auto-detected if empty)':'label column to drop (optional)'} value={col} onChange={e=>setCol(e.target.value)}/>}
      <button className="btn btn-p mt-2" disabled={busy||!file} onClick={predFile}>Predict file</button>
      {err&&<div className="text-danger text-sm mt-2">{err}</div>}</>}</div>
    {res.length>0&&<div className="card col-span-2"><div className="flex justify-between"><b>Predictions ({res.length})</b><button className="btn" onClick={csv}>Download CSV</button></div>
      <table className="w-full text-sm mt-2"><thead className="text-muted text-left"><tr><th>Input</th><th>Label</th><th>Confidence</th></tr></thead><tbody>{res.slice(0,500).map((r,i)=><tr key={i} className="border-t border-line"><td className="max-w-[500px] truncate">{r.name}</td><td>{r.label}</td><td>{r.confidence??'—'}</td></tr>)}</tbody></table></div>}</div>}
