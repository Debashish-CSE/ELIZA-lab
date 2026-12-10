import React,{useEffect,useState} from 'react'
import {Workflow as WF,Database,FlaskConical,Settings,Bot,Boxes,Sun,Moon} from 'lucide-react'
import {useStore} from './store'
import Setup from './Setup'
import Workflow from './Workflow'
import {Datasets,Experiments,SettingsTab,Assistant,Models} from './Pages'

const TOUR=['Pick a research domain in the top bar. Only that domain’s tools are shown.','Datasets tab: upload train/test data (or demo data) and inspect it.','Workflow tab: click tools on the left to add them, select a node to edit its parameters, drag between handles to change the order.','Choose the model in the Model node. Transformer models (⚡) train on your GPU. Enable grid/random search there.','Tick “Save trained model” in the Model node to reuse it on new data in the Models tab. Press Run. Compare results in Experiments, or ask the assistant to configure things for you.']
class Boundary extends React.Component<any,{e:any}>{state={e:null};static getDerivedStateFromError(e:any){return{e}}
  render(){return this.state.e?<div className="p-6"><div className="card"><b className="text-danger">Something went wrong in this view.</b><pre className="text-xs mt-2 whitespace-pre-wrap">{String(this.state.e)}</pre><button className="btn mt-3" onClick={()=>this.setState({e:null})}>Try again</button></div></div>:this.props.children}}
export default function App(){
  const [ready,setReady]=useState(false),[step,setStep]=useState(0)
  const s=useStore()
  useEffect(()=>{if(ready)s.init()},[ready])
  if(!ready)return <Setup onReady={()=>setReady(true)}/>
  if(!s.cat)return <div className="p-8">Loading…</div>
  const tabs:[string,any,string][]=[['workflow',WF,'Workflow'],['datasets',Database,'Datasets'],['experiments',FlaskConical,'Experiments'],['models',Boxes,'Models'],['settings',Settings,'Settings']]
  return <div className="h-full flex flex-col">
    <header className="flex items-center gap-4 px-4 h-12 border-b border-line">
      <span className="flex items-center gap-1.5"><FlaskConical size={18} className="text-accent"/><b className="text-base">ELIZA Lab</b><span className="text-xs text-muted hidden lg:inline">your AI research sidekick</span></span>
      <select className="inp !w-56" value={s.domain} onChange={e=>s.setDomain(e.target.value)} title="Research domain">{Object.entries(s.cat).map(([k,v])=><option key={k} value={k}>{v.label}</option>)}</select>
      <nav className="flex gap-1">{tabs.map(([k,I,l])=><button key={k} className={'btn '+(s.tab===k?'btn-p':'')} onClick={()=>useStore.setState({tab:k})}><I size={14}/>{l}</button>)}</nav>
      <button className="btn ml-auto" onClick={s.toggleTheme} title="Switch light / dark mode">{s.theme==='dark'?<Sun size={14}/>:<Moon size={14}/>}{s.theme==='dark'?'Light':'Dark'}</button><button className="btn" onClick={()=>useStore.setState({chatOpen:!s.chatOpen})}><Bot size={14}/>Assistant</button></header>
    <div className="flex-1 flex min-h-0"><main className="flex-1 min-w-0"><Boundary key={s.tab}>
      {s.tab==='workflow'&&<Workflow/>}{s.tab==='datasets'&&<Datasets/>}{s.tab==='experiments'&&<Experiments/>}{s.tab==='models'&&<Models/>}{s.tab==='settings'&&<SettingsTab/>}</Boundary></main>
      {s.chatOpen&&<Assistant/>}</div>
    {s.tour&&<div className="fixed inset-0 bg-black/60 grid place-items-center z-50"><div className="card w-[460px]"><div className="text-xs text-muted">Step {step+1} / {TOUR.length}</div><p className="mt-2">{TOUR[step]}</p>
      <div className="flex justify-end gap-2 mt-4"><button className="btn" onClick={()=>{localStorage.setItem('tour','1');useStore.setState({tour:false})}}>Skip</button>
        <button className="btn btn-p" onClick={()=>step<TOUR.length-1?setStep(step+1):(localStorage.setItem('tour','1'),useStore.setState({tour:false}))}>{step<TOUR.length-1?'Next':'Done'}</button></div></div></div>}</div>}
