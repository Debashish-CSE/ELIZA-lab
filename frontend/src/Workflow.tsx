import {useEffect,useRef,useState} from 'react'
import {ReactFlow,Background,Controls,Handle,Position,MiniMap} from '@xyflow/react'
import '@xyflow/react/dist/style.css'
import {Play,Square,Trash2,Info} from 'lucide-react'
import {useStore,compile,Item} from './store'
import {api,post} from './api'

export function ParamForm({item,vals,onChange}:{item:Item;vals:any;onChange:(k:string,v:any)=>void}){
  return <>{Object.entries(item.params).map(([k,p])=><div key={k}>
    <label className="lbl" title={p.help}>{k} <Info size={11} className="inline"/><span className="text-muted"> {p.help}</span></label>
    {p.type==='bool'?<input type="checkbox" checked={!!vals[k]} onChange={e=>onChange(k,e.target.checked)}/>
    :p.type==='choice'?<select className="inp" value={vals[k]} onChange={e=>onChange(k,e.target.value)}>{p.choices!.map(c=><option key={c}>{c}</option>)}</select>
    :p.type==='combo'?<><input className="inp" list={'dl'+k} value={vals[k]} onChange={e=>onChange(k,e.target.value)}/><datalist id={'dl'+k}>{p.choices!.map(c=><option key={c} value={c}/>)}</datalist></>
    :<input className="inp" type={p.type==='str'?'text':'number'} step="any" value={vals[k]} onChange={e=>onChange(k,e.target.value)}/>}</div>)}</>}

const COL:any={dataset:'border-emerald-500',pre:'border-sky-500',feat:'border-amber-500',model:'border-fuchsia-500'}
function StepNode({id,data,selected}:any){
  return <div className={`min-w-[190px] max-w-[240px] rounded-lg bg-panel border-2 ${COL[data.kind]} ${selected?'ring-2 ring-accent':''} px-3 py-2`}>
    {data.kind!=='dataset'&&<Handle type="target" position={Position.Left}/>}
    <div className="text-[10px] uppercase text-muted">{data.kind==='pre'?'Preprocess':data.kind==='feat'?'Features':data.kind}</div>
    <div className="font-medium">{data.label}</div>
    {data.kind==='model'&&<div className="text-xs text-muted">HPO: {data.hpo.method}</div>}
    {data.kind==='dataset'&&<div className="text-xs text-muted">{data.trainId?'train: '+data.trainId:'select a dataset →'}</div>}
    {data.kind!=='model'&&<Handle type="source" position={Position.Right}/>}</div>}
const nodeTypes={step:StepNode}

function Inspector(){
  const {sel,nodes,cat,domain,patchNode,remove,datasets}=useStore();const n=nodes.find(x=>x.id===sel)
  if(!n)return <div className="text-muted text-sm p-3">Select a node to edit its parameters. Hover ⓘ for explanations.</div>
  const d=n.data as any,c=cat![domain]
  if(d.kind==='dataset'){const L=datasets.filter(x=>x.domain===domain)
    return <div className="p-3"><b>Dataset</b>
      <label className="lbl">Training set</label><select className="inp" value={d.trainId} onChange={e=>patchNode('ds',{trainId:e.target.value})}><option value="">—</option>{L.map(x=><option key={x.id} value={x.id}>{x.name} [{x.role}, n={x.n}]</option>)}</select>
      <label className="lbl">Test set (optional)</label><select className="inp" value={d.testId} onChange={e=>patchNode('ds',{testId:e.target.value})}><option value="">— split from train —</option>{L.map(x=><option key={x.id} value={x.id}>{x.name} [{x.role}]</option>)}</select>
      <label className="lbl">Test fraction (if no test set)</label><input className="inp" type="number" step=".05" value={d.testSize} onChange={e=>patchNode('ds',{testSize:e.target.value})}/>
      <label className="lbl">Random seed (drives splits, models and search)</label><input className="inp" type="number" value={d.seed} onChange={e=>patchNode('ds',{seed:e.target.value})}/>
      <label className="lbl" title="How the model is evaluated">Evaluation protocol</label><select className="inp" value={d.protocol.type} onChange={e=>patchNode('ds',{protocol:{...d.protocol,type:e.target.value}})}><option value="holdout">Single hold-out split</option><option value="kfold">Stratified k-fold cross-validation</option><option value="seeds">Repeated random splits (seeds)</option></select>
      {d.protocol.type==='kfold'&&<><label className="lbl">Folds (k)</label><input className="inp" type="number" min={2} value={d.protocol.k} onChange={e=>patchNode('ds',{protocol:{...d.protocol,k:e.target.value}})}/></>}
      {d.protocol.type==='seeds'&&<><label className="lbl">Number of seeds</label><input className="inp" type="number" min={2} value={d.protocol.n_seeds} onChange={e=>patchNode('ds',{protocol:{...d.protocol,n_seeds:e.target.value}})}/></>}
      <p className="text-xs text-muted mt-2">k-fold and repeated seeds report mean ± std with 95% confidence intervals. Preprocessing and features are re-fitted inside every split, so there is no leakage.</p></div>}
  const item=d.kind==='pre'?c.preprocess[d.name]:d.kind==='feat'?c.features[d.name]:c.models[d.name]
  return <div className="p-3"><div className="flex justify-between"><b>{item.label}</b>{d.kind!=='model'&&<button className="btn" onClick={()=>remove(n.id)}><Trash2 size={13}/></button>}</div>
    <p className="text-xs text-muted mt-1">{item.help}</p>
    {d.kind==='model'&&<><label className="lbl">Model</label><select className="inp" value={d.name} onChange={e=>{const m=c.models[e.target.value];patchNode('model',{name:e.target.value,label:m.label,params:Object.fromEntries(Object.entries(m.params).map(([k,p]:any)=>[k,p.default])),hpo:{...d.hpo,grid:JSON.stringify(m.grid)}})}}>{Object.entries(c.models).map(([k,v]:any)=><option key={k} value={k}>{v.label}{v.kind==='transformer'?' ⚡GPU':''}</option>)}</select></>}
    <ParamForm item={item} vals={d.params} onChange={(k,v)=>patchNode(n.id,{params:{...d.params,[k]:v}})}/>
    {d.kind==='model'&&<label className="flex items-center gap-2 mt-3 text-sm" title="Stores the full fitted pipeline so you can run it on new data in the Models tab"><input type="checkbox" checked={!!d.saveModel} onChange={e=>patchNode('model',{saveModel:e.target.checked})}/>Save trained model for inference</label>}
    {d.kind==='model'&&<div className="mt-3 border-t border-line pt-2"><b className="text-sm">Hyper-parameter optimization</b>
      <label className="lbl">Method</label><select className="inp" value={d.hpo.method} onChange={e=>patchNode('model',{hpo:{...d.hpo,method:e.target.value}})}><option value="none">None</option><option value="grid">Grid search</option><option value="random">Randomized search</option></select>
      {item.kind!=='transformer'&&<><label className="lbl">CV folds</label><input className="inp" type="number" value={d.hpo.cv} onChange={e=>patchNode('model',{hpo:{...d.hpo,cv:e.target.value}})}/></>}
      <label className="lbl">n_iter (random)</label><input className="inp" type="number" value={d.hpo.n_iter} onChange={e=>patchNode('model',{hpo:{...d.hpo,n_iter:e.target.value}})}/>
      <label className="lbl">Search space (JSON: parameter → list)</label><textarea className="inp font-mono" rows={3} value={d.hpo.grid} onChange={e=>patchNode('model',{hpo:{...d.hpo,grid:e.target.value}})}/></div>}</div>}

export default function Workflow(){
  const s=useStore();const [run,setRun]=useState<any>(null),[err,setErr]=useState('');const timer=useRef<any>()
  useEffect(()=>()=>clearInterval(timer.current),[])
  useEffect(()=>{if(s.runTick>s.runDone){useStore.setState({runDone:s.runTick});go()}},[s.runTick])
  const go=async()=>{setErr('');try{const spec={...compile(s.domain,s.nodes,s.edges),analysis:s.analysis};if(!spec.train_id)throw new Error('Select a training dataset in the Dataset node.')
    const {run_id}=await post('run',spec);setRun({id:run_id,status:'running',progress:0,log:[]})
    timer.current=setInterval(async()=>{const r=await api('runs/'+run_id);setRun(r);if(!['running','queued'].includes(r.status)){clearInterval(timer.current);s.loadRuns()}},800)}catch(e:any){setErr(e.message)}}
  const c=s.cat![s.domain]
  return <div className="h-full grid grid-cols-[230px_1fr_300px] grid-rows-[1fr_auto] min-h-0">
    <div className="row-span-2 border-r border-line overflow-auto p-3">
      {([['pre','Preprocessing',c.preprocess],['feat','Feature extraction',c.features]] as any[]).map(([k,t,items])=><div key={k} className="mb-3"><div className="text-xs uppercase text-muted mb-1">{t}</div>
        {Object.entries(items).map(([n,v]:any)=><button key={n} title={v.help} className="btn w-full mb-1 justify-start" onClick={()=>s.add(k,n)}>+ {v.label}</button>)}</div>)}
      <p className="text-xs text-muted">Click to add. Drag between node handles to rewire; Delete removes a selected edge. Models are chosen in the Model node.</p></div>
    <div className="min-h-0"><ReactFlow nodes={s.nodes} edges={s.edges} nodeTypes={nodeTypes} onNodesChange={s.onNodes} onEdgesChange={s.onEdges} onConnect={s.onConnect}
      onNodeClick={(_,n)=>useStore.setState({sel:n.id})} onPaneClick={()=>useStore.setState({sel:null})} fitView colorMode={s.theme as any}><Background/><Controls/><MiniMap pannable/></ReactFlow></div>
    <div className="row-span-2 border-l border-line overflow-auto"><Inspector/></div>
    <div className="border-t border-line p-2 flex items-center gap-3">
      <button className="btn btn-p" disabled={['running','queued'].includes(run?.status)} onClick={go}><Play size={14}/>Run experiment</button>
      <select className="inp !w-44" value={s.analysis} onChange={e=>useStore.setState({analysis:e.target.value})} title="Ablation re-runs the experiment with each component removed; learning curve trains on growing fractions of the data"><option value="none">Single experiment</option><option value="ablation">Ablation study</option><option value="learning_curve">Learning curve</option></select>
      {['running','queued'].includes(run?.status)&&<button className="btn" onClick={()=>post(`runs/${run.id}/cancel`)}><Square size={14}/>Cancel</button>}
      <div className="flex-1 h-2 bg-panel2 rounded overflow-hidden"><div className="h-full bg-solid transition-all" style={{width:(run?.progress||0)+'%'}}/></div>
      <span className="text-xs text-muted w-16">{run?.status||'idle'}</span>
      <div className="text-xs font-mono text-muted max-w-[40%] truncate" title={(run?.log||[]).join('\n')}>{err?<span className="text-danger">{err}</span>:run?.error?<span className="text-danger">{run.error}</span>:(run?.log||[]).slice(-1)[0]}</div></div></div>}
