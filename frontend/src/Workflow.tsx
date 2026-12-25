import {useEffect,useState} from 'react'
import {ReactFlow,Background,Controls,Handle,Position,MiniMap,Panel,BackgroundVariant} from '@xyflow/react'
import '@xyflow/react/dist/style.css'
import {Play,Square,Trash2,Sparkles} from 'lucide-react'
import {useStore,compile,Item} from './store'
import {api,post} from './api'

const RANGE:Record<string,[number,number]>={epochs:[1,30],batch_size:[4,128],n_estimators:[10,1000],n_neighbors:[1,31],max_length:[16,512]}
export function ParamForm({item,vals,onChange}:{item:Item;vals:any;onChange:(k:string,v:any)=>void}){
  const all=Object.entries(item.params),show=([k,p]:any)=>{const v=vals[k],changed=String(v)!==String(p.default);return <div key={k} className="mt-3">
    <div className="flex justify-between text-sm font-medium"><label htmlFor={'p'+k}>{k.replace(/_/g,' ')}</label>{changed&&<button className="text-xs text-accent underline" onClick={()=>onChange(k,p.default)}>Reset to {String(p.default)}</button>}</div>
    <p className="text-xs text-muted mb-1">{p.help}</p>
    {p.type==='bool'?<button id={'p'+k} role="switch" aria-checked={!!v} onClick={()=>onChange(k,!v)} className={'w-10 h-5 rounded-full p-0.5 '+(v?'bg-solid':'bg-line')}><span className={'block w-4 h-4 rounded-full bg-white transition '+(v?'translate-x-5':'')}/></button>
    :p.type==='choice'?<div className="flex gap-1">{p.choices!.map(c=><button key={c} className={'btn '+(v===c?'btn-p':'')} onClick={()=>onChange(k,c)}>{c}</button>)}</div>
    :p.type==='combo'?<><input id={'p'+k} className="inp" list={'dl'+k} value={v} onChange={e=>onChange(k,e.target.value)}/><datalist id={'dl'+k}>{p.choices!.map(c=><option key={c} value={c}/>)}</datalist></>
    :<>{RANGE[k]&&<input type="range" aria-label={k} className="w-full" min={RANGE[k][0]} max={RANGE[k][1]} value={v} onChange={e=>onChange(k,+e.target.value)}/>}<input id={'p'+k} className="inp" type={p.type==='str'?'text':'number'} step="any" value={v} onChange={e=>onChange(k,e.target.value)}/></>}</div>}
  return <>{all.slice(0,4).map(show)}{all.length>4&&<details className="mt-3"><summary className="cursor-pointer text-sm font-semibold">Advanced ({all.length-4})</summary>{all.slice(4).map(show)}</details>}</>}

const COL:any={dataset:['#047857','Dataset'],pre:['#0369a1','Preprocess'],feat:['#b45309','Features'],model:['#a21caf','Model']}
function StepNode({data,selected}:any){
  const [color,title]=COL[data.kind],set=Object.entries(data.params||{}).slice(0,1)
  return <div className={`w-[190px] rounded-xl bg-panel border border-line shadow-md cursor-pointer ${selected?'ring-2 ring-accent':''}`}>
    {data.kind!=='dataset'&&<Handle type="target" position={Position.Top}/>}
    <div className="text-[10px] text-white px-2 rounded-t-xl" style={{background:color}}>{title}</div>
    <div className="px-2 py-1"><div className="text-xs font-semibold truncate">{data.label}</div>
      {set.map(([k,v])=><div key={k} className="text-xs text-muted flex justify-between gap-2"><span>{k}</span><span className="truncate">{String(v)}</span></div>)}
      {data.kind==='dataset'&&<div className="text-xs text-muted">{data.trainId?'train: '+data.trainId:'Click to choose data'}</div>}</div>
    {data.kind!=='model'&&<Handle type="source" position={Position.Bottom}/>}</div>}
const nodeTypes={step:StepNode}

function Inspector(){
  const {sel,nodes,cat,domain,patchNode,remove,datasets}=useStore();const n=nodes.find(x=>x.id===sel)
  if(!n)return <div className="text-muted text-sm p-3">Select a node to edit its parameters. Hover ⓘ for explanations.</div>
  const d=n.data as any,c=cat![domain]
  if(d.kind==='dataset'){const L=datasets.filter(x=>x.domain===domain)
    return <div className="p-3"><b>Dataset</b>
      <label className="lbl">Training set</label><select className="inp" aria-label="Training set" value={d.trainId} onChange={e=>patchNode('ds',{trainId:e.target.value})}><option value="">—</option>{L.map(x=><option key={x.id} value={x.id}>{x.name} [{x.role}, n={x.n}]</option>)}</select>
      <label className="lbl">Test set (optional)</label><select className="inp" aria-label="Test set" value={d.testId} onChange={e=>patchNode('ds',{testId:e.target.value})}><option value="">— split from train —</option>{L.map(x=><option key={x.id} value={x.id}>{x.name} [{x.role}]</option>)}</select>
      <label className="lbl">Test fraction (if no test set)</label><input className="inp" aria-label="Test fraction" type="number" step=".05" value={d.testSize} onChange={e=>patchNode('ds',{testSize:e.target.value})}/>
      <label className="lbl">Random seed (drives splits, models and search)</label><input className="inp" aria-label="Random seed" type="number" value={d.seed} onChange={e=>patchNode('ds',{seed:e.target.value})}/>
      <label className="lbl" title="How the model is evaluated">Evaluation protocol</label><select className="inp" aria-label="Evaluation protocol" value={d.protocol.type} onChange={e=>patchNode('ds',{protocol:{...d.protocol,type:e.target.value}})}><option value="holdout">Single hold-out split</option><option value="kfold">Stratified k-fold cross-validation</option><option value="seeds">Repeated random splits (seeds)</option></select>
      {d.protocol.type==='kfold'&&<><label className="lbl">Folds (k)</label><input className="inp" aria-label="Folds" type="number" min={2} value={d.protocol.k} onChange={e=>patchNode('ds',{protocol:{...d.protocol,k:e.target.value}})}/></>}
      {d.protocol.type==='seeds'&&<><label className="lbl">Number of seeds</label><input className="inp" aria-label="Number of seeds" type="number" min={2} value={d.protocol.n_seeds} onChange={e=>patchNode('ds',{protocol:{...d.protocol,n_seeds:e.target.value}})}/></>}
      <p className="text-xs text-muted mt-2">k-fold and repeated seeds report mean ± std with 95% confidence intervals. Preprocessing and features are re-fitted inside every split, so there is no leakage.</p></div>}
  const item=d.kind==='pre'?c.preprocess[d.name]:d.kind==='feat'?c.features[d.name]:c.models[d.name]
  return <div className="p-3"><div className="flex justify-between"><b>{item.label}</b>{d.kind!=='model'&&<button className="btn" onClick={()=>remove(n.id)}><Trash2 size={13}/></button>}</div>
    <p className="text-xs text-muted mt-1">{item.help}</p>
    {d.kind==='model'&&<><label className="lbl">Model</label><select className="inp" aria-label="Model" value={d.name} onChange={e=>{const m=c.models[e.target.value];patchNode('model',{name:e.target.value,label:m.label,params:Object.fromEntries(Object.entries(m.params).map(([k,p]:any)=>[k,p.default])),hpo:{...d.hpo,grid:JSON.stringify(m.grid)}})}}>{Object.entries(c.models).map(([k,v]:any)=><option key={k} value={k}>{v.label}{v.kind==='transformer'?' ⚡GPU':''}</option>)}</select></>}
    <ParamForm item={item} vals={d.params} onChange={(k,v)=>patchNode(n.id,{params:{...d.params,[k]:v}})}/>
    {d.kind==='model'&&<label className="flex items-center gap-2 mt-3 text-sm" title="Stores the full fitted pipeline so you can run it on new data in the Models tab"><input type="checkbox" checked={!!d.saveModel} onChange={e=>patchNode('model',{saveModel:e.target.checked})}/>Save trained model for inference</label>}
    {d.kind==='model'&&<div className="mt-3 border-t border-line pt-2"><b className="text-sm">Hyper-parameter optimization</b>
      <label className="lbl">Method</label><select className="inp" aria-label="Search method" value={d.hpo.method} onChange={e=>patchNode('model',{hpo:{...d.hpo,method:e.target.value}})}><option value="none">None</option><option value="grid">Grid search</option><option value="random">Randomized search</option></select>
      {item.kind!=='transformer'&&<><label className="lbl">CV folds</label><input className="inp" aria-label="Search CV folds" type="number" value={d.hpo.cv} onChange={e=>patchNode('model',{hpo:{...d.hpo,cv:e.target.value}})}/></>}
      <label className="lbl">n_iter (random)</label><input className="inp" aria-label="Random search iterations" type="number" value={d.hpo.n_iter} onChange={e=>patchNode('model',{hpo:{...d.hpo,n_iter:e.target.value}})}/>
      <label className="lbl">Search space (JSON: parameter → list)</label><textarea aria-label="Search space as JSON" className="inp font-mono" rows={3} value={d.hpo.grid} onChange={e=>patchNode('model',{hpo:{...d.hpo,grid:e.target.value}})}/></div>}</div>}

export default function Workflow(){
  const s=useStore();const run=s.run,setRun=(r:any)=>useStore.setState({run:r}),[err,setErr]=useState(''),[rec,setRec]=useState<any>(null)
  const suggest=async()=>{try{const d:any=s.nodes.find(n=>n.id==='ds')!.data,m:any=s.nodes.find(n=>n.id==='model')!.data;if(!d.trainId){useStore.setState({sel:'ds'});throw new Error('Choose a training dataset first.')}setErr('');setRec(await api(`recommend/${d.trainId}?model=${m.name}`))}catch(e:any){setErr(e.message)}}
  useEffect(()=>{if(s.runTick>s.runDone){useStore.setState({runDone:s.runTick});go()}},[s.runTick])
  const go=async()=>{setErr('');try{const spec={...compile(s.domain,s.nodes,s.edges),analysis:s.analysis,project:s.project||undefined};if(!spec.train_id)throw new Error('Select a training dataset in the Dataset node.')
    const {run_id}=await post('run',spec);setRun({id:run_id,status:'running',progress:0,log:[]})
    const timer:any=setInterval(async()=>{const r=await api('runs/'+run_id);setRun(r);if(!['running','queued'].includes(r.status)){clearInterval(timer);s.loadRuns()}},800)}catch(e:any){setErr(e.message)}}
  const c=s.cat![s.domain]
  return <div className="h-full grid grid-cols-[230px_1fr_300px] grid-rows-[1fr_auto] min-h-0">
    <div data-tour="palette" className="row-span-2 border-r border-line overflow-auto p-3">
      {([['pre','Preprocessing',c.preprocess],['feat','Feature extraction',c.features]] as any[]).map(([k,t,items])=><details key={k} open className="mb-3 border-l-4 pl-2" style={{borderColor:COL[k][0]}}><summary className="text-sm font-semibold cursor-pointer mb-1">{t}</summary>
        {Object.entries(items).map(([n,v]:any)=><button key={n} title={v.help} draggable onDragStart={e=>e.dataTransfer.setData('step',k+':'+n)} className="btn w-full mb-1 justify-start cursor-grab" onClick={()=>s.add(k,n)}>⠿ <span className="text-left">{v.label}</span></button>)}</details>)}
      <p className="text-xs text-muted">Drag a step onto the canvas or click it. Press Ctrl+K to search. Drag between node handles to rewire; Delete removes a selected edge. Models are chosen in the Model node.</p></div>
    <div data-tour="canvas" className="min-h-0 bg-canvas" onDragOver={e=>e.preventDefault()} onDrop={e=>{const [k,n]=e.dataTransfer.getData('step').split(':');if(n)s.add(k as any,n)}}><ReactFlow nodes={s.nodes} edges={s.edges} nodeTypes={nodeTypes} onNodesChange={s.onNodes} onEdgesChange={s.onEdges} onConnect={s.onConnect}
      onNodeClick={(_,n)=>useStore.setState({sel:n.id})} onPaneClick={()=>useStore.setState({sel:null})} key={s.domain+s.nodes.length+(s.chatOpen?"a":"")} fitView fitViewOptions={{maxZoom:1.1,padding:.15}} minZoom={.2} panOnScroll colorMode={s.theme as any}><Background variant={BackgroundVariant.Dots} gap={18} size={1.5}/><Panel position="top-right"><button className="btn btn-p" onClick={suggest}><Sparkles size={14}/>Recommend settings</button>{rec&&<div className="card w-72 mt-2 shadow-lg"><ul className="text-xs list-disc pl-4 space-y-1">{rec.why.map((t:string)=><li key={t}>{t}</li>)}</ul><div className="flex gap-2 mt-2"><button className="btn btn-p" onClick={()=>{s.applySpec(rec.spec);setRec(null)}}>Apply</button><button className="btn" onClick={()=>setRec(null)}>Dismiss</button></div></div>}</Panel><Controls/></ReactFlow></div>
    <div className="row-span-2 border-l border-line overflow-auto"><Inspector/></div>
    <div className="border-t border-line p-2 flex items-center gap-3">
      <button data-tour="run" className="btn btn-p" disabled={['running','queued'].includes(run?.status)} onClick={go}><Play size={14}/>Run experiment</button>
      <select className="inp !w-44" aria-label="Analysis mode" value={s.analysis} onChange={e=>useStore.setState({analysis:e.target.value})} title="Ablation re-runs the experiment with each component removed; learning curve trains on growing fractions of the data"><option value="none">Single experiment</option><option value="ablation">Ablation study</option><option value="learning_curve">Learning curve</option></select>
      {['running','queued'].includes(run?.status)&&<button className="btn" onClick={()=>post(`runs/${run.id}/cancel`)}><Square size={14}/>Cancel</button>}
      <div className="flex-1 h-2 bg-panel2 rounded overflow-hidden"><div className="h-full bg-solid transition-all" style={{width:(run?.progress||0)+'%'}}/></div>
      <span className="text-xs text-muted w-16">{run?.status||'idle'}</span>
      <div className="text-xs font-mono text-muted max-w-[40%] truncate" title={(run?.log||[]).join('\n')}>{err?<span className="text-danger">{err}</span>:run?.error?<span className="text-danger">{run.error}</span>:(run?.log||[]).slice(-1)[0]}</div></div></div>}
