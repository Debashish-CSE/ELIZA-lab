import {useEffect,useRef,useState} from 'react'
import {api,inTauri} from './api'
export default function Setup({onReady}:{onReady:()=>void}){
  const [log,setLog]=useState<string[]>([]),[err,setErr]=useState(''),[cuda,setCuda]=useState(localStorage.getItem('cuda')||''),[phase,setPhase]=useState('choose')
  const box=useRef<HTMLPreElement>(null)
  const wait=async()=>{for(;;){try{await api('health');return onReady()}catch{await new Promise(r=>setTimeout(r,1000))}}}
  const start=async(c:string)=>{localStorage.setItem('cuda',c);setCuda(c);setPhase('run')
    if(!inTauri()){setLog(['Browser mode: start the engine with  python run.py']);return wait()}
    const {invoke}=await import('@tauri-apps/api/core'),{listen}=await import('@tauri-apps/api/event')
    await listen<string>('setup-log',e=>setLog(l=>[...l.slice(-300),e.payload]))
    try{await invoke('ensure_backend',{cuda:c});await wait()}catch(e:any){setErr(String(e))}}
  useEffect(()=>{(async()=>{try{await api('health');onReady()}catch{if(cuda)start(cuda)}})()},[])
  useEffect(()=>{box.current?.scrollTo(0,1e9)},[log])
  return <div className="h-full grid place-items-center"><div className="card w-[640px]">
    <h1 className="text-xl font-semibold">✨ ELIZA Lab <span className="text-sm font-normal text-muted">your AI research sidekick</span></h1>
    <p className="text-xs text-muted mt-1">Named after ELIZA, the first chatbot (Joseph Weizenbaum, MIT, 1966): the ancestor of every assistant that turns plain language into action.</p>
    {phase==='choose'?<><p className="text-muted mt-2">First launch installs the Python AI engine (about 1–3 GB with GPU support). Choose the PyTorch build:</p>
      <div className="grid grid-cols-3 gap-2 mt-4">{[['auto','Auto-detect GPU'],['cu124','NVIDIA CUDA'],['cpu','CPU only']].map(([v,l])=><button key={v} className="btn btn-p justify-center" onClick={()=>start(v)}>{l}</button>)}</div></>
    :<><p className="text-muted mt-2">Preparing the engine… this happens once.</p><pre ref={box} className="mt-3 h-64 overflow-auto text-xs bg-sunk p-2 rounded">{log.join('\n')}</pre>
      {err&&<div className="text-danger mt-2">{err} <button className="btn ml-2" onClick={()=>{setErr('');start(cuda)}}>Retry</button></div>}</>}
  </div></div>}
