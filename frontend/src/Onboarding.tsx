import {useEffect,useLayoutEffect,useRef,useState} from 'react'
import {X,ChevronDown,ChevronUp} from 'lucide-react'
import {useStore} from './store'

type Step={target?:string;tab?:string;title:string;body:string;place?:'right'|'bottom'|'left'|'top'}
export const STEPS:Step[]=[
 {title:'Welcome to ELIZA Lab',body:'A workbench for machine-learning experiments: load data, build a pipeline from boxes, run it, and compare results. This one-minute tour shows where everything is. You can leave at any time (Esc) and replay it from Settings.'},
 {target:'domain',tab:'workflow',title:'Choose your research area',body:'Text (NLP), images (computer vision) or tables (data science). Only the tools for that area are shown everywhere in the app.',place:'bottom'},
 {target:'nav',title:'Move around here',body:'Projects keep experiments together. Workflow builds a pipeline. Datasets holds your data. Paper to flow turns a paper into a pipeline. RAG tests document search. Experiments lists every run. Models are saved for predictions. Notebooks imports Colab or Jupyter files.',place:'right'},
 {target:'dataset-add',tab:'datasets',title:'Start with some data',body:'Upload a CSV or JSON file, import a folder (including a synced Google Drive folder), or click “Use demo data” to try everything without your own files. The panel below shows problems the app finds in your data.',place:'right'},
 {target:'palette',tab:'workflow',title:'Pick pipeline steps',body:'Click a step to add it, or drag it onto the canvas. Preprocessing cleans the data; features turn it into numbers.',place:'right'},
 {target:'canvas',title:'Your pipeline, top to bottom',body:'Each box is a step. Click a box to change its settings on the right; defaults are sensible. “Recommend settings” suggests a setup from your data and model. Choose your dataset in the green Dataset box and a model in the purple Model box.',place:'left'},
 {target:'run',title:'Run it',body:'Press Run experiment. The progress bar shows what is happening. You can leave the tab; the run continues.',place:'top'},
 {target:'history',tab:'experiments',title:'Read your results',body:'Every run is listed here. Click a row for charts, errors and “Suggested next experiments”, then approve any suggestion to run it. Tick rows to compare runs or export them.',place:'bottom'},
 {target:'assistant',title:'Ask the assistant',body:'Describe what you want in plain English, for example “lowercase, TF-IDF, linear SVM with grid search”. It sets up the canvas and offers a “Run now” button; nothing starts without your approval.',place:'right'},
 {target:'cmdk',title:'Shortcut',body:'Press Ctrl+K anywhere to search commands: switch tabs, add steps, run, or toggle dark mode.',place:'bottom'},
 {title:'You are ready',body:'A “Getting started” checklist in the corner tracks your first steps. Replay this tour any time from Settings. Happy experimenting!'}]

function place(r:DOMRect|null,w:number,h:number,pref?:string){
  const W=window.innerWidth,H=window.innerHeight,m=12,clamp=(v:number,lo:number,hi:number)=>Math.max(lo,Math.min(v,hi))
  if(!r)return{left:(W-w)/2,top:Math.max(m,(H-h)/3)}
  const opts:Record<string,{left:number;top:number;ok:boolean}>={
    right:{left:r.right+16,top:r.top,ok:r.right+16+w<W-m},bottom:{left:r.left,top:r.bottom+16,ok:r.bottom+16+h<H-m},
    left:{left:r.left-w-16,top:r.top,ok:r.left-w-16>m},top:{left:r.left,top:r.top-h-16,ok:r.top-h-16>m}}
  const o=[pref,'right','bottom','left','top'].map(k=>k&&opts[k]).find(x=>x&&x.ok)||{left:(W-w)/2,top:(H-h)/2}
  return{left:clamp(o.left,m,W-w-m),top:clamp(o.top,m,H-h-m)}}

export function Tour(){
  const [i,setI]=useState(0),[rect,setRect]=useState<DOMRect|null>(null),[pos,setPos]=useState<{left:number;top:number}>({left:20,top:20}),pop=useRef<HTMLDivElement>(null),step=STEPS[i]
  const finish=()=>{localStorage.setItem('tour','1');useStore.setState({tour:false})}
  useEffect(()=>{if(step.tab)useStore.setState({tab:step.tab})},[i])
  useEffect(()=>{
    const find=()=>step.target?document.querySelector(`[data-tour="${step.target}"]`):null
    let last='';const upd=()=>{const el=find(),r=el?el.getBoundingClientRect():null,k=r?`${r.left|0},${r.top|0},${r.width|0},${r.height|0}`:'';if(k!==last){last=k;setRect(r)}}
    find()?.scrollIntoView({block:'nearest',inline:'nearest'});upd();const t=setInterval(upd,150);addEventListener('resize',upd)
    return()=>{clearInterval(t);removeEventListener('resize',upd)}},[i])
  useLayoutEffect(()=>{const p=pop.current;if(p){setPos(place(rect,p.offsetWidth,p.offsetHeight,step.place));p.focus()}},[rect,i])
  const next=()=>i<STEPS.length-1?setI(i+1):finish(),back=()=>setI(Math.max(0,i-1))
  const key=(e:React.KeyboardEvent)=>{
    if(e.key==='Escape'){e.preventDefault();finish()}else if(e.key==='ArrowRight'){e.preventDefault();next()}else if(e.key==='ArrowLeft'){e.preventDefault();back()}
    else if(e.key==='Tab'){const f=Array.from(pop.current!.querySelectorAll<HTMLButtonElement>('button')).filter(b=>!b.disabled);if(!f.length)return;const a=document.activeElement,first=f[0],last=f[f.length-1]
      if(e.shiftKey&&(a===first||a===pop.current)){e.preventDefault();last.focus()}else if(!e.shiftKey&&a===last){e.preventDefault();first.focus()}}}
  return <div className="fixed inset-0 z-[60]" onKeyDown={key}>
    {rect?<div aria-hidden className="absolute rounded-lg pointer-events-none ring-2 ring-accent transition-all duration-200" style={{left:rect.left-6,top:rect.top-6,width:rect.width+12,height:rect.height+12,boxShadow:'0 0 0 9999px rgba(10,14,35,.62)'}}/>:<div aria-hidden className="absolute inset-0 bg-black/60"/>}
    <div ref={pop} role="dialog" aria-modal="true" aria-labelledby="tour-title" aria-describedby="tour-body" tabIndex={-1} className="card absolute w-[380px] shadow-2xl outline-none" style={pos}>
      <div className="flex items-center gap-2"><div className="flex gap-1" aria-hidden>{STEPS.map((_,k)=><span key={k} className={'h-1.5 rounded-full transition-all '+(k===i?'w-5 bg-solid':'w-1.5 '+(k<i?'bg-solid opacity-50':'bg-line'))}/>)}</div><span className="ml-auto text-xs text-muted">Step {i+1} of {STEPS.length}</span></div>
      <h2 id="tour-title" className="text-base font-semibold mt-3">{step.title}</h2><p id="tour-body" className="text-sm mt-1 leading-relaxed">{step.body}</p>
      <div className="flex items-center gap-2 mt-4"><button className="btn" onClick={finish}>Skip tour</button><span className="ml-auto flex gap-2">{i>0&&<button className="btn" onClick={back}>Back</button>}<button className="btn btn-p" onClick={next}>{i<STEPS.length-1?'Next':'Start using ELIZA Lab'}</button></span></div>
      <p className="text-xs text-muted mt-2">Keyboard: ← → to move, Esc to leave.</p></div></div>}

export function GettingStarted(){
  const s=useStore(),[open,setOpen]=useState(true),[,tick]=useState(0),[gone,setGone]=useState(!!localStorage.getItem('gs'))
  useEffect(()=>{const t=setInterval(()=>tick(n=>n+1),1000);return()=>clearInterval(t)},[])
  const done=s.runs.filter(r=>r.result)
  useEffect(()=>{if(s.tab==='experiments'&&done.length)localStorage.setItem('gs_results','1')},[s.tab,done.length])
  if(s.tour||gone)return null
  const items:[string,boolean,string,()=>void][]=[
    ['Add a dataset (demo data is fine)',s.datasets.length>0,'Open Datasets',()=>useStore.setState({tab:'datasets'})],
    ['Choose it in the Dataset box of your workflow',!!(s.nodes.find((n:any)=>n.id==='ds')?.data as any)?.trainId,'Open Workflow',()=>useStore.setState({tab:'workflow'})],
    ['Run your first experiment',done.length>0,'Open Workflow',()=>useStore.setState({tab:'workflow'})],
    ['Look at the results and suggestions',!!localStorage.getItem('gs_results'),'Open Experiments',()=>useStore.setState({tab:'experiments'})],
    ['Create a project to keep experiments together',s.projects.length>0,'Open Projects',()=>useStore.setState({tab:'projects'})],
    ['Ask the assistant for something',!!localStorage.getItem('gs_asked'),'Open assistant',()=>useStore.setState({chatOpen:true})]]
  const n=items.filter(x=>x[1]).length,close=()=>{localStorage.setItem('gs','1');setGone(true)}
  return <section aria-label="Getting started checklist" className="fixed bottom-4 z-40 w-72 card shadow-xl !p-0" style={{right:s.chatOpen?340:16}}>
    <div className="flex items-center gap-2 px-3 py-2"><b className="text-sm">Getting started</b><span className="text-xs text-muted">{n} of {items.length}</span>
      <button className="ml-auto btn !p-1" aria-label={open?'Collapse checklist':'Expand checklist'} aria-expanded={open} onClick={()=>setOpen(!open)}>{open?<ChevronDown size={14}/>:<ChevronUp size={14}/>}</button>
      <button className="btn !p-1" aria-label="Close checklist" title="Close for good" onClick={close}><X size={14}/></button></div>
    <div className="h-1 bg-line mx-3 rounded" role="progressbar" aria-valuemin={0} aria-valuemax={items.length} aria-valuenow={n} aria-label="Getting started progress"><div className="h-1 rounded bg-solid transition-all" style={{width:`${n/items.length*100}%`}}/></div>
    {open&&<ul className="p-3 space-y-2">{n===items.length?<li className="text-sm text-ok">All set. You have used every main feature. You can close this now.</li>:items.map(([t,d,go,fn])=><li key={t} className="flex items-start gap-2 text-sm">
      <span aria-hidden className={'mt-0.5 w-4 h-4 shrink-0 rounded-full border grid place-items-center text-[10px] '+(d?'bg-ok border-ok text-white':'border-line')}>{d?'✓':''}</span>
      <span className={d?'text-muted line-through':''}><span className="sr-only">{d?'Done: ':'To do: '}</span>{t}</span>{!d&&<button className="ml-auto btn !py-0 text-xs shrink-0" onClick={fn}>{go.replace('Open ','')}</button>}</li>)}</ul>}</section>}
