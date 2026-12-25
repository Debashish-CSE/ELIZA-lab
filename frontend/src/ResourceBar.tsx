import {useEffect,useState} from 'react'
import {api} from './api'

const chip='px-2 py-0.5 rounded bg-sunk text-xs whitespace-nowrap'
export default function ResourceBar(){
  const [r,setR]=useState<any>(null)
  useEffect(()=>{let t:any;const tick=()=>{if(document.visibilityState==='visible')api('resources').then(setR).catch(()=>{});t=setTimeout(tick,3000)};tick();return()=>clearTimeout(t)},[])
  if(!r)return null
  const hot=(x:number,lim=90)=>x>lim?'text-danger font-semibold':''
  return <div className="flex items-center gap-1" aria-label="System resources" role="group">
    {r.cpu!=null&&<span className={chip+' '+hot(r.cpu)}>CPU {Math.round(r.cpu)}%</span>}
    {r.ram&&<span className={chip+' '+hot(r.ram.percent)}>RAM {r.ram.used_gb}/{r.ram.total_gb} GB</span>}
    {r.gpu&&<span className={chip} title={r.gpu.name}>GPU {Math.round(r.gpu.util)}% · {Math.round(r.gpu.mem_used_mb/1024*10)/10}/{Math.round(r.gpu.mem_total_mb/1024*10)/10} GB</span>}
    {r.disk&&<span className={chip+' '+(r.disk.free_gb<5?'text-danger font-semibold':'')} title={r.disk.path}>Disk {r.disk.free_gb} GB free</span>}
    {r.warnings.map((w:string)=><span key={w} role="status" className="text-xs text-danger max-w-xs truncate" title={w}>⚠ {w}</span>)}</div>}
