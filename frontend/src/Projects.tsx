import {useEffect,useState} from 'react'
import {LineChart,Line,XAxis,YAxis,Tooltip,ResponsiveContainer,CartesianGrid} from 'recharts'
import {api,post} from './api'
import {useStore} from './store'

export function Projects(){
  const {projects,project,runs,loadProjects,loadRuns,setProject,loadSpec}=useStore();const [name,setName]=useState(''),[goal,setGoal]=useState('')
  useEffect(()=>{loadProjects();loadRuns()},[])
  const add=async()=>{const p=await post('projects',{name,goal});setName('');setGoal('');await loadProjects();setProject(p.id)}
  const cur=projects.find(p=>p.id===project),mine=runs.filter(r=>r.spec.project===project),done=mine.filter(r=>r.result)
  const best=done.length?done.reduce((a,b)=>b.result.f1>a.result.f1?b:a):null
  return <div className="p-4 h-full overflow-auto space-y-4">
    <div className="flex flex-wrap gap-3">{projects.map(p=><button key={p.id} onClick={()=>setProject(p.id)} className={'card text-left w-60 '+(p.id===project?'!border-accent ring-2 ring-accent':'')}><b>{p.name}</b><div className="text-xs text-muted truncate">{p.goal||'No goal written'}</div><div className="text-xs mt-2">{runs.filter(r=>r.spec.project===p.id).length} experiments</div></button>)}
      <div className="card w-72 space-y-1"><input className="inp" placeholder="New project name" value={name} onChange={e=>setName(e.target.value)}/><input className="inp" placeholder="Research question or goal" value={goal} onChange={e=>setGoal(e.target.value)}/><button className="btn btn-p" disabled={!name.trim()} onClick={add}>Create project</button></div></div>
    {cur&&<><div className="card"><div className="flex justify-between gap-2"><div><b className="text-base">{cur.name}</b><p className="text-muted text-sm">{cur.goal}</p></div>
        <button className="btn h-fit" onClick={async()=>{if(!confirm('Delete this project? Its experiments are kept.'))return;await api('projects/'+cur.id,{method:'DELETE'});setProject('');loadProjects()}}>Delete project</button></div>
      <p className="text-sm mt-2">New runs are saved to this project.{best&&` Best so far: ${best.id} (${best.spec.model.name}), macro-F1 ${best.result.f1.toFixed(3)}.`}</p>
      {done.length>1&&<div className="h-48 mt-2"><ResponsiveContainer><LineChart data={done.map(r=>({id:r.id,f1:+r.result.f1.toFixed(4)}))}><CartesianGrid stroke="var(--line)"/><XAxis dataKey="id"/><YAxis domain={[0,1]}/><Tooltip/><Line dataKey="f1" name="macro-F1" stroke="var(--solid)" strokeWidth={2}/></LineChart></ResponsiveContainer></div>}</div>
      {mine.length>0&&<div className="card overflow-auto"><table className="w-full text-sm"><thead className="text-muted text-left"><tr><th>Experiment</th><th>Accuracy</th><th>Macro-F1</th><th>MCC</th><th title="Wall-clock time of the whole run">Seconds (total)</th><th>Note or status</th><th/></tr></thead><tbody>
        {mine.map((r,i)=><tr key={r.id} className={'border-t border-line '+(r===best?'bg-accentSoft':'')}><td title={r.id}>#{i+1} {[...(r.spec.features||[]).map((f:any)=>f.name),r.spec.model.name].join(' + ')}</td>{['accuracy','f1','mcc'].map(k=><td key={k}>{r.result?r.result[k].toFixed(3):'—'}</td>)}<td>{r.duration_s??r.train_seconds??'—'}</td><td className={r.error?'text-danger':''}>{r.error||r.note||r.status}</td><td><button className="btn" onClick={()=>loadSpec(r.spec)}>Reopen</button></td></tr>)}</tbody></table></div>}
      {!mine.length&&<p className="text-muted">No experiments yet. Run one from the Workflow tab.</p>}</>}</div>}

export function FolderImport({onDone}:{onDone:()=>void}){
  const domain=useStore(s=>s.domain);const [d,setD]=useState<any>(null),[msg,setMsg]=useState('')
  const go=(p='')=>api('folders?path='+encodeURIComponent(p)).then(x=>{setD(x);setMsg('')}).catch(e=>setMsg(e.message))
  const take=async(path:string)=>{setMsg('Importing…');try{const r=await post('folders/import',{path,domain});setMsg(`Imported ${r.kind} ${r.name}.`);onDone()}catch(e:any){setMsg(e.message)}}
  if(!d)return <div className="card col-span-2"><b>Import from a folder or synced Drive</b><p className="text-sm text-muted">Google Drive for desktop, OneDrive and Dropbox folders appear here once they are synced to this computer.</p><button className="btn mt-2" onClick={()=>go()}>Browse folders</button> <span className="text-danger text-sm">{msg}</span></div>
  return <div className="card col-span-2"><div className="flex flex-wrap gap-1">{d.roots.map((r:string)=><button key={r} className="btn" onClick={()=>go(r)}>{r}</button>)}</div>
    <div className="flex gap-2 my-2"><button className="btn" onClick={()=>go(d.parent)}>Up</button><input key={d.path} className="inp" aria-label="Folder path" defaultValue={d.path} onKeyDown={e=>e.key==='Enter'&&go(e.currentTarget.value)}/>{domain==='cv'&&<button className="btn" onClick={()=>take(d.path)}>Import class folders</button>}</div>
    <div className="max-h-64 overflow-auto">{d.items.map((i:any)=><button key={i.path} className="block w-full text-left text-sm px-2 py-1 rounded hover:bg-panel2" onClick={()=>i.dir?go(i.path):take(i.path)}>{i.dir?'📁':'📄'} {i.name}</button>)}</div><div role="status" className="text-sm mt-1">{msg}</div></div>}
