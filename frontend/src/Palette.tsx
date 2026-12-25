import {useEffect,useState} from 'react'
import {useStore} from './store'

export default function Palette({tabs}:{tabs:[string,any,string][]}){
  const [open,setOpen]=useState(false),[q,setQ]=useState(''),[i,setI]=useState(0);const s=useStore()
  useEffect(()=>{const h=(e:KeyboardEvent)=>{if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='k'){e.preventDefault();setOpen(o=>!o);setQ('');setI(0)}if(e.key==='Escape')setOpen(false)};addEventListener('keydown',h);return()=>removeEventListener('keydown',h)},[])
  if(!open||!s.cat)return null
  const c=s.cat[s.domain],flow=(f:()=>void)=>()=>{useStore.setState({tab:'workflow'});f()}
  const all:[string,()=>void][]=[...tabs.map(([k,,l])=>['Go to '+l,()=>useStore.setState({tab:k})] as [string,()=>void]),
    ...(['pre','feat'] as const).flatMap(k=>Object.entries(k==='pre'?c.preprocess:c.features).map(([n,v])=>['Add step: '+v.label,flow(()=>s.add(k,n))] as [string,()=>void])),
    ['Run experiment',flow(()=>useStore.setState({runTick:s.runTick+1}))],['Switch light / dark',s.toggleTheme]]
  const hits=all.filter(([l])=>l.toLowerCase().includes(q.toLowerCase())),pick=(n:number)=>{hits[n]?.[1]();setOpen(false)}
  return <div className="fixed inset-0 bg-black/40 z-50 flex justify-center items-start pt-24" onClick={()=>setOpen(false)}><div role="dialog" aria-modal="true" aria-label="Command palette" className="card w-[520px] shadow-2xl" onClick={e=>e.stopPropagation()}>
    <input autoFocus aria-label="Command" className="inp" placeholder="Type a command or step name" value={q} onChange={e=>{setQ(e.target.value);setI(0)}} onKeyDown={e=>{if(e.key==='Enter')pick(i);if(e.key==='ArrowDown'){e.preventDefault();setI(Math.min(i+1,hits.length-1))}if(e.key==='ArrowUp'){e.preventDefault();setI(Math.max(i-1,0))}}}/>
    <div className="max-h-72 overflow-auto mt-2">{hits.map(([l],n)=><button key={l} ref={el=>{if(n===i)el?.scrollIntoView({block:'nearest'})}} className={'block w-full text-left px-2 py-1 rounded '+(n===i?'bg-accentSoft':'')} onClick={()=>pick(n)}>{l}</button>)}</div></div></div>}
