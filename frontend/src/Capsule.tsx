import {useEffect,useState} from 'react'
import {api,post,BASE} from './api'
import {useStore} from './store'

export default function Capsules(){
  const ds=useStore(s=>s.datasets),[cap,setCap]=useState<any>(null),[pick,setPick]=useState<Record<string,string>>({}),[test,setTest]=useState<Record<string,string>>({}),[out,setOut]=useState<Record<string,any>>({}),[msg,setMsg]=useState('')
  useEffect(()=>{useStore.getState().loadDatasets()},[])
  const upload=async(f?:File)=>{if(!f)return;setMsg('');try{const fd=new FormData();fd.append('file',f);const c=await api('capsules',{method:'POST',body:fd});setCap(c);setPick(Object.fromEntries(c.runs.map((r:any)=>[r.id,r.matches[0]?.id||''])));setOut({})}catch(e:any){setMsg(e.message)}}
  const verify=async(r:any)=>{setMsg('');try{const {run_id}=await post(`capsules/${cap.cid}/verify`,{run:r.id,dataset_id:pick[r.id],test_id:test[r.id]});setOut(o=>({...o,[r.id]:{status:'running'}}))
    const t=setInterval(async()=>{const c=await api(`capsules/${cap.cid}/check/${run_id}`);setOut(o=>({...o,[r.id]:c}));if(c.status==='done'||c.status==='error'||c.status==='interrupted'||c.status==='cancelled')clearInterval(t)},1500)}catch(e:any){setMsg(e.message)}}
  return <div className="card"><b>Research capsules</b> <span className="text-xs text-muted">tick runs above and use Export capsule; import one here to check it reproduces on your copy of the data</span>
    <div className="mt-2"><input type="file" accept=".zip" aria-label="Import capsule" onChange={e=>{upload(e.target.files?.[0]);e.target.value=''}}/></div>
    {cap&&<table className="w-full text-sm mt-2"><thead className="text-muted text-left"><tr><th>Run</th><th>Model</th><th>Original F1</th><th>Your dataset</th><th/><th>Result</th></tr></thead><tbody>{cap.runs.map((r:any)=><tr key={r.id} className="border-t border-line align-top"><td>{r.id}</td><td>{r.spec.model.name}</td><td>{r.result.f1?.toFixed(3)}</td>
      <td><select className="inp" aria-label="Training dataset" value={pick[r.id]} onChange={e=>setPick({...pick,[r.id]:e.target.value})}><option value="">Choose…</option>{ds.map(d=><option key={d.id} value={d.id}>{d.name} ({d.id}){r.matches.some((m:any)=>m.id===d.id)?' ✓ same data':''}</option>)}</select>
        {r.needs_test&&<select className="inp mt-1" aria-label="Test dataset" value={test[r.id]||''} onChange={e=>setTest({...test,[r.id]:e.target.value})}><option value="">Test set…</option>{ds.map(d=><option key={d.id} value={d.id}>{d.name} ({d.id})</option>)}</select>}
        {!r.matches.length&&<div className="text-xs text-warn">No dataset here matches the original fingerprint.</div>}</td>
      <td><button className="btn" disabled={!pick[r.id]||out[r.id]?.status==='running'} onClick={()=>verify(r)}>Verify</button></td>
      <td>{out[r.id]&&(out[r.id].verdict?<div><b className={out[r.id].verdict==='not reproduced'?'text-danger':'text-ok'}>{out[r.id].verdict}</b><div className="text-xs text-muted">{Object.entries(out[r.id].diff).map(([k,v]:any)=>`${k} ${v>=0?'+':''}${v.toFixed(4)}`).join(', ')}</div>{Object.keys(out[r.id].env_changes).length>0&&<div className="text-xs text-warn">Environment differs: {Object.keys(out[r.id].env_changes).join(', ')}</div>}</div>:<span className="text-muted">{out[r.id].error||out[r.id].status}</span>)}</td></tr>)}</tbody></table>}
    <div role="alert" className="text-danger text-sm">{msg}</div></div>}
