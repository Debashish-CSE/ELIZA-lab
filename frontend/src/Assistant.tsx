import {useEffect,useRef,useState} from 'react'
import {Send,Undo2,Trash2} from 'lucide-react'
import {api,post} from './api'
import {useStore} from './store'

type Msg={u:boolean;t:string;undo?:()=>void;undone?:boolean;run?:'ask'|'started'|'declined';warn?:string}
const HELLO='Hi! Tell me what experiment you want in plain English, or pick a suggestion below. I set it up on the canvas, and nothing runs until you press “Run now”.'

export function Assistant(){
  const domain=useStore(s=>s.domain),runs=useStore(s=>s.runs),datasets=useStore(s=>s.datasets),cat=useStore(s=>s.cat)
  const [m,setM]=useState(''),[msgs,setMsgs]=useState<Msg[]>([{u:false,t:HELLO}]),[busy,setBusy]=useState(false),[sug,setSug]=useState<{label:string;prompt:string}[]>([])
  const end=useRef<HTMLDivElement>(null),done=runs.filter(r=>r.result)
  useEffect(()=>{api(`chat/suggestions?domain=${domain}&runs=${done.length}&datasets=${datasets.length}`).then(setSug).catch(()=>setSug([]))},[domain,done.length,datasets.length])
  useEffect(()=>{end.current?.scrollIntoView({block:'end'})},[msgs,busy])
  const set=(i:number,p:Partial<Msg>)=>setMsgs(x=>x.map((y,j)=>j===i?{...y,...p}:y))
  const send=async(text:string)=>{const t=text.trim();if(!t||busy)return;setM('');setBusy(true);setMsgs(x=>[...x,{u:true,t}]);localStorage.setItem('gs_asked','1')
    try{
      const st=useStore.getState(),model=(st.nodes.find((n:any)=>n.id==='model')?.data as any)?.name
      const r=await post('chat',{message:t,context:{domain,datasets:datasets.length,model,runs:done.map(x=>({id:x.id,model:x.spec.model.name,f1:x.result.f1,accuracy:x.result.accuracy}))}})
      const spec={...(r.spec||{})},wantsRun=!!spec.run;delete spec.run;let undo:(()=>void)|undefined
      if(Object.keys(spec).length){const before={nodes:st.nodes,edges:st.edges,analysis:st.analysis};st.patchSpec(spec);undo=()=>useStore.setState(before)}
      const heavy=(cat as any)?.[domain]?.models?.[spec.model||model]?.kind==='transformer'
      setMsgs(x=>[...x,{u:false,t:r.reply,undo,run:wantsRun?'ask':undefined,warn:wantsRun&&heavy?'This model is a transformer: it can take a long time and may download a model the first time.':undefined}])
    }catch(e:any){setMsgs(x=>[...x,{u:false,t:`Sorry, that did not work: ${e.message}. Check Settings > Assistant, or try again.`}])}
    setBusy(false)}
  const start=(i:number)=>{useStore.setState({tab:'workflow',runTick:useStore.getState().runTick+1});set(i,{run:'started'})}
  return <aside aria-label="Assistant" className="w-80 border-l border-line flex flex-col min-h-0" data-tour="assistant-panel"><div className="p-3 font-medium border-b border-line flex items-center">Assistant<button className="ml-auto btn !p-1" aria-label="Clear conversation" title="Clear conversation" onClick={()=>setMsgs([{u:false,t:HELLO}])}><Trash2 size={14}/></button></div>
    <div className="flex-1 overflow-auto p-3 space-y-2" role="log" aria-live="polite" aria-label="Conversation">{msgs.map((x,i)=><div key={i} className={'text-sm rounded-md p-2 '+(x.u?'bg-accentSoft ml-6':'bg-panel2 mr-6')}>{x.t}
      {x.undo&&<div className="mt-2"><button className="btn !py-0.5 text-xs" disabled={x.undone} onClick={()=>{x.undo!();set(i,{undone:true})}}><Undo2 size={12}/>{x.undone?'Undone':'Undo changes'}</button></div>}
      {x.run==='ask'&&<div className="mt-2 border-t border-line pt-2">{x.warn&&<p className="text-xs text-warn mb-1">{x.warn}</p>}<div className="flex gap-2"><button className="btn btn-p text-xs" onClick={()=>start(i)}>Run now</button><button className="btn text-xs" onClick={()=>set(i,{run:'declined'})}>Not now</button></div></div>}
      {x.run==='started'&&<p className="text-xs text-ok mt-1">Run started. Watch progress in the Workflow tab.</p>}{x.run==='declined'&&<p className="text-xs text-muted mt-1">Okay, nothing was started.</p>}</div>)}
      {busy&&<div className="text-sm text-muted p-2" role="status">Thinking…</div>}<div ref={end}/></div>
    <div className="px-2 pt-2 border-t border-line" role="group" aria-label="Suggested prompts"><div className="text-xs text-muted mb-1">Try asking</div><div className="flex flex-wrap gap-1 max-h-28 overflow-auto">{sug.map(x=><button key={x.label} className="btn !py-0.5 text-xs" title={x.prompt} disabled={busy} onClick={()=>send(x.prompt)}>{x.label}</button>)}</div></div>
    <div className="p-2 flex gap-1"><input className="inp" aria-label="Message to the assistant" value={m} disabled={busy} onChange={e=>setM(e.target.value)} onKeyDown={e=>e.key==='Enter'&&send(m)} placeholder="Ask or instruct…"/><button className="btn btn-p" aria-label="Send" disabled={busy||!m.trim()} onClick={()=>send(m)}><Send size={14}/></button></div></aside>}
