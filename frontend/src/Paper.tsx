import {useState} from 'react'
import {api,post} from './api'
import {useStore} from './store'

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
    {plan&&<><div className="card"><b>Proposed pipeline</b> <span className="text-xs text-muted">{plan.source==='assistant'?'read by your assistant':'keyword matching only (set a model in Settings > Assistant for better results)'}</span>
      {plan.items.map((i:any,n:number)=><div key={n} className="border-t border-line mt-2 pt-2"><div className="flex gap-2 text-sm"><b>{i.label}</b><span className="text-muted">{Object.entries(i.params).map(([k,v])=>`${k}=${v}`).join(', ')}</span><span className={'ml-auto text-xs '+(i.verified?'text-ok':'text-warn')}>{i.verified?'quote found in paper':'quote not found: check'}</span></div>{i.quote&&<p className="text-xs text-muted italic">“{i.quote}”</p>}</div>)}
      {plan.spec.protocol&&<p className="text-sm mt-2">Evaluation: {plan.spec.protocol.k}-fold cross-validation</p>}</div>
      {plan.not_reproduced.length>0&&<div className="card"><b className="text-warn">Not reproduced</b><ul className="text-sm list-disc pl-5">{plan.not_reproduced.map((t:string)=><li key={t}>{t}</li>)}</ul></div>}
      <button className="btn btn-p" onClick={build}>Build this flow, then add my dataset</button></>}
    <div role="alert" className="text-danger text-sm">{msg}</div></div>}
