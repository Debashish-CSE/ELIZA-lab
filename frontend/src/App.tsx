import React,{useEffect,useState} from 'react'
import {Workflow as WF,Database,FlaskConical,Settings,Bot,Boxes,Sun,Moon,NotebookText,FolderKanban,BookOpen,FileText} from 'lucide-react'
import {useStore} from './store'
import Setup from './Setup'
import Workflow from './Workflow'
import Notebooks from './Notebooks'
import {Projects} from './Projects'
import Palette from './Palette'
import Rag from './Rag'
import Paper from './Paper'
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
  const tabs:[string,any,string][]=[['projects',FolderKanban,'Projects'],['workflow',WF,'Workflow'],['datasets',Database,'Datasets'],['paper',FileText,'Paper to flow'],['rag',BookOpen,'RAG'],['experiments',FlaskConical,'Experiments'],['models',Boxes,'Models'],['notebooks',NotebookText,'Notebooks'],['settings',Settings,'Settings']]
  return <div className="h-full flex">
    <nav className="w-44 shrink-0 bg-rail text-white flex flex-col gap-1 p-2"><b className="flex items-center gap-2 text-base px-2 py-2"><FlaskConical size={18}/>ELIZA Lab</b>
      {tabs.map(([k,I,l])=><button key={k} aria-current={s.tab===k} className={'rail '+(s.tab===k?'rail-on':'')} onClick={()=>useStore.setState({tab:k})}><I size={16}/>{l}</button>)}
      <button className="rail mt-auto" onClick={()=>useStore.setState({chatOpen:!s.chatOpen})}><Bot size={16}/>Assistant</button><button className="rail" onClick={s.toggleTheme}>{s.theme==='dark'?<Sun size={16}/>:<Moon size={16}/>}{s.theme==='dark'?'Light':'Dark'}</button></nav>
    <div className="flex-1 flex flex-col min-w-0"><header className="flex items-center gap-3 px-4 h-12 bg-panel border-b border-line">
      <select className="inp !w-60" aria-label="Research domain" value={s.domain} onChange={e=>s.setDomain(e.target.value)}>{Object.entries(s.cat).map(([k,v])=><option key={k} value={k}>{v.label}</option>)}</select>
      <select className="inp !w-52" aria-label="Project" value={s.project} onChange={e=>s.setProject(e.target.value)}><option value="">No project</option>{s.projects.map(x=><option key={x.id} value={x.id}>{x.name}</option>)}</select>
      <span className="ml-auto text-xs text-muted">Ctrl+K for commands</span></header><Palette tabs={tabs}/>
    <div className="flex-1 flex min-h-0"><main className="flex-1 min-w-0"><Boundary key={s.tab}>
      {s.tab==='projects'&&<Projects/>}{s.tab==='rag'&&<Rag/>}{s.tab==='paper'&&<Paper/>}{s.tab==='workflow'&&<Workflow/>}{s.tab==='datasets'&&<Datasets/>}{s.tab==='experiments'&&<Experiments/>}{s.tab==='models'&&<Models/>}{s.tab==='notebooks'&&<Notebooks/>}{s.tab==='settings'&&<SettingsTab/>}</Boundary></main>
      {s.chatOpen&&<Assistant/>}</div></div>
    {s.tour&&<div className="fixed inset-0 bg-black/60 grid place-items-center z-50"><div className="card w-[460px]"><div className="text-xs text-muted">Step {step+1} / {TOUR.length}</div><p className="mt-2">{TOUR[step]}</p>
      <div className="flex justify-end gap-2 mt-4"><button className="btn" onClick={()=>{localStorage.setItem('tour','1');useStore.setState({tour:false})}}>Skip</button>
        <button className="btn btn-p" onClick={()=>step<TOUR.length-1?setStep(step+1):(localStorage.setItem('tour','1'),useStore.setState({tour:false}))}>{step<TOUR.length-1?'Next':'Done'}</button></div></div></div>}</div>}
