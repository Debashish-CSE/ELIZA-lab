import {useEffect,useState} from 'react'
import {api,post} from './api'
import {useStore} from './store'

export default function Advisor({id}:{id:string}){
  const [list,setList]=useState<any[]>([]),[done,setDone]=useState<Record<string,string>>({}),[msg,setMsg]=useState('')
  useEffect(()=>{setList([]);setDone({});api('advisor/'+id).then(setList).catch(e=>setMsg(e.message))},[id])
  const go=async(s:any)=>{if(!confirm(`Start this run?\n\n${s.title}\nCost: ${s.cost}`))return;try{const r=await post(`advisor/${id}/run`,{id:s.id});setDone(d=>({...d,[s.id]:r.run_id}));useStore.getState().loadRuns()}catch(e:any){setMsg(e.message)}}
  return <div className="card"><b>Suggested next experiments</b> <span className="text-xs text-muted">rule-based, from this run's results; nothing runs until you approve it</span>
    {list.length===0&&!msg&&<p className="text-sm text-muted mt-1">No suggestions for this run.</p>}
    {list.map(s=><div key={s.id} className="border-t border-line mt-2 pt-2"><div className="flex items-center gap-2"><b className="text-sm">{s.title}</b><span className="text-xs text-muted">{s.runnable?s.cost:'Needs your attention, not a run'}</span>
      {s.runnable&&<button className="btn ml-auto" disabled={!!done[s.id]} onClick={()=>go(s)}>{done[s.id]?`Started ${done[s.id]}`:'Approve and run'}</button>}</div><p className="text-xs text-muted">{s.why}</p></div>)}
    <div role="alert" className="text-danger text-sm">{msg}</div></div>}
