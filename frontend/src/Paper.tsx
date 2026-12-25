import {useEffect,useState} from 'react'
import {api,post} from './api'
import {useStore} from './store'

const VC:any={'consistent':'text-ok','lower than reported':'text-danger','higher than reported':'text-warn','not measured':'text-muted'}
export function Scorecard({base,origin='paper'}:{base:string;origin?:string}){
  const runs=useStore(x=>x.runs).filter(r=>r.result),[claims,setClaims]=useState<any[]>([]),[src,setSrc]=useState(''),[run,setRun]=useState(''),[card,setCard]=useState<any>(null),[msg,setMsg]=useState('')
  useEffect(()=>{useStore.getState().loadRuns()},[])
  const go=async(f:()=>Promise<void>)=>{setMsg('');try{await f()}catch(e:any){setMsg(e.message)}}
  return <div className="card"><b>Reproduction scorecard</b><p className="text-sm text-muted">Compare the results {origin==='notebook'?'the notebook recorded':'the paper reports'} with a finished run of yours.</p>
    <button className="btn mt-2" onClick={()=>go(async()=>{const r=await post(`${base}/claims`,{});setClaims(r.claims);setSrc(r.source);setCard(null)})}>Find reported results</button>
    {src&&<span className="text-xs text-muted ml-2">{src==='assistant'?'read by your assistant':src==='recorded outputs'?'taken from the notebook’s saved outputs':'keyword matching: check each number'}</span>}
    {claims.map((c,n)=><div key={n} className="border-t border-line mt-2 pt-2 text-sm"><div className="flex items-center gap-2"><b className="w-40 truncate" title={c.metric}>{c.metric}</b>
      <input className="inp !w-24" aria-label={`Reported ${c.key}`} type="number" step="any" value={c.value} onChange={e=>setClaims(claims.map((x,i)=>i===n?{...x,value:+e.target.value}:x))}/>
      <span className={'text-xs '+(c.verified?'text-ok':'text-warn')}>{c.verified?(src==='recorded outputs'?'recorded':'sentence found'):'sentence not found'}</span><button className="ml-auto text-danger text-xs" onClick={()=>setClaims(claims.filter((_,i)=>i!==n))}>Remove</button></div><p className="text-xs text-muted italic">“{c.quote}”</p></div>)}
    {claims.length>0&&<div className="flex gap-2 mt-2"><select className="inp" aria-label="Run to compare" value={run} onChange={e=>setRun(e.target.value)}><option value="">Choose a finished run</option>{runs.map(r=><option key={r.id} value={r.id}>{r.id} · {r.spec.model.name} · macro-F1 {r.result.f1.toFixed(3)}</option>)}</select>
      <button className="btn btn-p" disabled={!run} onClick={()=>go(async()=>setCard(await post(`${base}/scorecard`,{run_id:run,claims})))}>Compare</button></div>}
    {card&&<><table className="w-full text-sm mt-3"><thead className="text-muted text-left"><tr><th>Metric</th><th>Reported</th><th>Yours</th><th>Difference</th><th>Verdict</th></tr></thead><tbody>
      {card.rows.map((r:any,n:number)=><tr key={n} className="border-t border-line" title={r.basis}><td>{r.key}</td><td>{r.claimed.toFixed(3)}</td><td>{r.achieved==null?'—':r.achieved.toFixed(3)}</td><td>{r.diff==null?'—':(r.diff>0?'+':'')+r.diff.toFixed(3)}</td><td className={VC[r.verdict]}>{r.verdict}</td></tr>)}</tbody></table><p className="text-xs text-muted mt-2">{card.caveat}</p></>}
    <div role="alert" className="text-danger text-sm">{msg}</div></div>}

export function PlanView({plan,onBuild,label,origin='paper'}:{plan:any;onBuild:()=>void;label:string;origin?:string}){
  return <><div className="card"><b>Proposed pipeline</b> <span className="text-xs text-muted">{plan.source==='assistant'?'read by your assistant':'keyword matching only (set a model in Settings > Assistant for better results)'}</span>
      {plan.items.map((i:any,n:number)=><div key={n} className="border-t border-line mt-2 pt-2"><div className="flex gap-2 text-sm"><b>{i.label}</b><span className="text-muted">{Object.entries(i.params).map(([k,v])=>`${k}=${v}`).join(', ')}</span><span className={'ml-auto text-xs '+(i.verified?'text-ok':'text-warn')}>{i.verified?`text found in ${origin}`:'text not found: check'}</span></div>{i.quote&&<p className="text-xs text-muted italic">“{i.quote}”</p>}</div>)}
      {plan.spec.protocol&&<p className="text-sm mt-2">Evaluation: {plan.spec.protocol.k}-fold cross-validation</p>}</div>
      {plan.not_reproduced.length>0&&<div className="card"><b className="text-warn">Not reproduced</b><ul className="text-sm list-disc pl-5">{plan.not_reproduced.map((t:string)=><li key={t}>{t}</li>)}</ul></div>}
      <button className="btn btn-p" onClick={onBuild}>{label}</button></>}

export default function Paper(){
  const s=useStore();const [paper,setPaper]=useState<any>(null),[plan,setPlan]=useState<any>(null),[dom,setDom]=useState(s.domain),[msg,setMsg]=useState(''),[busy,setBusy]=useState(false)
  const run=async(f:()=>Promise<void>)=>{setBusy(true);setMsg('');try{await f()}catch(e:any){setMsg(e.message)}setBusy(false)}
  const upload=(f?:File)=>f&&run(async()=>{const fd=new FormData();fd.append('file',f);setPlan(null);setPaper(await api('paper',{method:'POST',body:fd}))})
  const build=()=>{s.loadSpec(plan.spec);useStore.setState({tab:'workflow'})}
  return <div className="h-full overflow-auto p-4 max-w-3xl mx-auto space-y-3">
    <div className="card"><b>Turn a paper into a workflow</b><p className="text-sm text-muted">Upload a paper (.pdf, .txt, .md). The assistant reads the method, you review each step against the paper, then add your own dataset. Papers go to your assistant provider unless it runs locally.</p>
      <input type="file" className="mt-2" aria-label="Paper" accept=".pdf,.txt,.md" onChange={e=>{upload(e.target.files?.[0]);e.target.value=''}}/></div>
    {paper&&<div className="card flex flex-wrap items-center gap-2"><span className="mr-auto text-sm">{paper.name}, {paper.chars.toLocaleString()} characters</span>
      <select className="inp !w-64" aria-label="Domain" value={dom} onChange={e=>setDom(e.target.value)}>{Object.entries(s.cat!).map(([k,v])=><option key={k} value={k}>{v.label}</option>)}</select>
      <button className="btn btn-p" disabled={busy} onClick={()=>run(async()=>setPlan(await post(`paper/${paper.id}/plan`,{domain:dom})))}>{busy?'Reading…':'Extract methodology'}</button></div>}
    {plan&&<PlanView plan={plan} onBuild={build} label="Build this flow, then add my dataset"/>}
    {paper&&<Scorecard base={`paper/${paper.id}`}/>}
    <div role="alert" className="text-danger text-sm">{msg}</div></div>}
