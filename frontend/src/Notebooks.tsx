import {useEffect,useState} from 'react'
import {api,post,BASE} from './api'
import {PlanView,Scorecard} from './Paper'
import {useStore} from './store'

const Table=({head,rows}:{head:string[];rows:any[][]})=>rows.length?<div className="overflow-auto max-h-72"><table className="w-full text-sm"><thead className="text-muted text-left"><tr>{head.map(h=><th key={h} className="pr-3">{h}</th>)}</tr></thead>
  <tbody>{rows.map((r,i)=><tr key={i} className="border-t border-line align-top">{r.map((v,j)=><td key={j} className="pr-3 break-all">{v}</td>)}</tr>)}</tbody></table></div>:<p className="text-muted text-sm">None found.</p>
const Section=({title,note,children}:any)=><div className="card"><b>{title}</b> <span className="text-xs text-muted">{note}</span>{children}</div>
const last=(list:any[])=>Object.fromEntries((list||[]).map(x=>[x.name,JSON.stringify(x.value)+(x.percent?'%':'')]))

function Reproduce({nb}:{nb:any}){
  const s=useStore();const [dom,setDom]=useState(s.domain),[plan,setPlan]=useState<any>(null),[msg,setMsg]=useState('')
  useEffect(()=>{setPlan(null);setMsg('')},[nb.id])
  return <div className="card space-y-2"><div><b>Reproduce in ELIZA Lab</b> <span className="text-xs text-muted">build a workflow from this notebook's code, run it on your data, then compare with the notebook's recorded metrics. If an assistant model is set, the notebook code is sent to its provider.</span></div>
    <div className="flex gap-2"><select className="inp !w-64" aria-label="Domain for the new workflow" value={dom} onChange={e=>setDom(e.target.value)}>{Object.entries(s.cat!).map(([k,v])=><option key={k} value={k}>{v.label}</option>)}</select>
      <button className="btn btn-p" onClick={async()=>{setMsg('');try{setPlan(await post(`notebooks/${nb.id}/plan`,{domain:dom}))}catch(e:any){setMsg(e.message)}}}>Build workflow from code</button></div>
    {plan&&<PlanView plan={plan} onBuild={()=>{s.loadSpec(plan.spec);useStore.setState({tab:'workflow'})}} label="Open this flow, then add my dataset" origin="notebook"/>}
    <Scorecard base={`notebooks/${nb.id}`} origin="notebook"/><div role="alert" className="text-danger text-sm">{msg}</div></div>}

export default function Notebooks(){
  const [list,setList]=useState<any[]>([]),[q,setQ]=useState(''),[cur,setCur]=useState<any>(null),[other,setOther]=useState<any>(null),[err,setErr]=useState(''),[busy,setBusy]=useState(false)
  const load=()=>api('notebooks?q='+encodeURIComponent(q)).then(setList).catch(e=>setErr(e.message))
  useEffect(()=>{load()},[q])
  const upload=async(files:FileList|null)=>{setBusy(true);setErr('')
    for(const f of Array.from(files||[])){const fd=new FormData();fd.append('file',f);try{setCur(await api('notebooks',{method:'POST',body:fd}))}catch(e:any){setErr(`${f.name}: ${e.message}`)}}
    setOther(null);setBusy(false);load()}
  const remove=async()=>{if(!confirm(`Delete the imported copy of ${cur.name}?`))return;await api('notebooks/'+cur.id,{method:'DELETE'});setCur(null);load()}
  const diff=(key:string)=>{const a=last(cur[key]),b=last(other[key]);return Object.keys({...a,...b}).map(k=>[k,a[k]??'—',b[k]??'—'])}
  return <div className="h-full grid grid-cols-[260px_1fr] min-h-0">
    <aside className="border-r border-line overflow-auto p-3 space-y-2">
      <label className="btn btn-p w-full justify-center cursor-pointer">{busy?'Importing…':'Import .ipynb'}<input type="file" accept=".ipynb" multiple className="sr-only" onChange={e=>{upload(e.target.files);e.target.value=''}}/></label>
      <input className="inp" aria-label="Search notebooks" placeholder="Search code, libraries, lr=2e-05" value={q} onChange={e=>setQ(e.target.value)}/>
      {err&&<div role="alert" className="text-danger text-sm">{err}</div>}
      {list.map(n=><button key={n.id} className={'btn w-full !block text-left '+(cur?.id===n.id?'border-accent':'')} onClick={async()=>{setCur(await api('notebooks/'+n.id));setOther(null)}}>
        <div className="truncate">{n.name}</div><div className="text-xs text-muted">{n.cells} cells, {n.metrics} metrics, {n.errors} errors</div></button>)}
      {!list.length&&<p className="text-muted text-sm">{q?'No matches.':'Import a Jupyter or Colab notebook to start.'}</p>}
    </aside>
    <div className="overflow-auto p-4 space-y-4">{!cur?<p className="text-muted">Select a notebook. Its code is read, never executed.</p>:<>
      <div className="flex flex-wrap gap-2 items-center"><b className="text-base mr-auto">{cur.name}</b>
        <select className="inp !w-56" aria-label="Compare with" value={other?.id||''} onChange={async e=>setOther(e.target.value?await api('notebooks/'+e.target.value):null)}><option value="">Compare with…</option>{list.filter(n=>n.id!==cur.id).map(n=><option key={n.id} value={n.id}>{n.name}</option>)}</select>
        <a className="btn" href={`${BASE}/api/notebooks/${cur.id}/original`} download>Original file</a><button className="btn" onClick={remove}>Delete</button></div>
      {cur.warnings.map((w:string)=><div key={w} className="text-warn text-sm">{w}</div>)}
      {other&&<><Section title="Parameter differences" note={`${cur.name} vs ${other.name}`}><Table head={['Parameter','This','Other']} rows={diff('params')}/></Section>
        <Section title="Metric comparison" note="last recorded value of each"><Table head={['Metric','This','Other']} rows={diff('metrics')}/></Section></>}
      <Reproduce nb={cur}/>
      <Section title="Metrics" note="recorded in saved outputs"><Table head={['Metric','Value','Cell']} rows={cur.metrics.map((m:any)=>[m.name,m.value+(m.percent?'%':''),m.cell])}/></Section>
      <Section title="Errors" note="recorded"><Table head={['Error','Message','Cell']} rows={cur.errors.map((e:any)=>[e.name,e.message,e.cell])}/></Section>
      <Section title="Parameters" note="inferred from code"><Table head={['Name','Value','Cell']} rows={cur.params.map((p:any)=>[p.name,JSON.stringify(p.value),p.cell])}/></Section>
      {[['Models and training','models'],['Datasets','datasets'],['Preprocessing','preprocessing']].map(([t,k])=><Section key={k} title={t} note="inferred from code"><Table head={['Call','Code','Cell']} rows={cur[k].map((m:any)=>[m.name,<code className="text-xs">{m.code}</code>,m.cell])}/></Section>)}
      <Section title="Libraries" note="inferred from imports"><p className="text-sm">{cur.libraries.join(', ')||'None found.'}</p></Section>
      <Section title="Cells and outputs" note="in file order; [n] is the recorded run order">{cur.cells.map((c:any)=><div key={c.n} className="mt-3"><div className="text-xs text-muted">Cell {c.n} {c.type==='code'?`[${c.count??' '}]`:c.type}</div>
        <pre className="text-xs bg-sunk p-2 rounded overflow-auto max-h-64 whitespace-pre-wrap">{c.source}</pre>
        {c.outputs.map((o:any,i:number)=>o.image?<img key={i} src={o.image} alt={`Output of cell ${c.n}`} className="max-w-full mt-1 bg-white rounded"/>:<pre key={i} className="text-xs border border-line p-2 rounded mt-1 overflow-auto max-h-48">{o.text}</pre>)}</div>)}</Section></>}
    </div></div>}
