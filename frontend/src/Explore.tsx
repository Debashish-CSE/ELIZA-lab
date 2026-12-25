import {useEffect,useState} from 'react'
import {BarChart,Bar,XAxis,YAxis,Tooltip,ResponsiveContainer} from 'recharts'
import {api} from './api'
import {useStore} from './store'

const Mini=({head,rows}:{head:string[];rows:any[][]})=><table className="w-full text-xs"><thead className="text-muted text-left"><tr>{head.map(h=><th key={h} className="pr-2">{h}</th>)}</tr></thead><tbody>{rows.map((r,i)=><tr key={i} className="border-t border-line">{r.map((v,j)=><td key={j} className="pr-2 break-all">{v}</td>)}</tr>)}</tbody></table>

export default function Explore(){
  const ds=useStore(s=>s.datasets),[id,setId]=useState(''),[r,setR]=useState<any>(null),[err,setErr]=useState('')
  useEffect(()=>{if(!id&&ds.length)setId(ds[ds.length-1].id)},[ds])
  useEffect(()=>{setR(null);setErr('');if(id)api(`datasets/${id}/eda`).then(setR).catch(e=>setErr(e.message))},[id])
  return <div className="card col-span-2"><div className="flex items-center gap-2"><b>Explore data</b><select className="inp !w-72" aria-label="Dataset to explore" value={id} onChange={e=>setId(e.target.value)}>{ds.map(d=><option key={d.id} value={d.id}>{d.name} ({d.role}, n={d.n})</option>)}</select></div>
    {err&&<div role="alert" className="text-danger text-sm">{err}</div>}{!ds.length&&<p className="text-sm text-muted">Add a dataset to see automatic findings.</p>}
    {r&&<div className="mt-3 space-y-3">
      <div><div className="text-sm font-semibold">Findings</div>{r.findings.length?r.findings.map((f:any,i:number)=><div key={i} className={'text-sm flex gap-2 '+(f.level==='warn'?'text-warn':'')}><span aria-hidden>{f.level==='warn'?'⚠':'ℹ'}</span><span><span className="sr-only">{f.level}: </span>{f.text}</span></div>):<p className="text-sm text-ok">No problems found by the automatic checks.</p>}</div>
      {r.histogram&&<div className="h-44"><div className="text-xs text-muted">{r.hist_label}</div><ResponsiveContainer><BarChart data={r.histogram}><XAxis dataKey="range" tick={{fontSize:10}}/><YAxis tick={{fontSize:10}}/><Tooltip/><Bar dataKey="count" fill="var(--solid)"/></BarChart></ResponsiveContainer></div>}
      {r.top_words&&<div className="grid grid-cols-2 gap-3">{Object.entries(r.top_words).map(([c,w]:any)=><div key={c}><div className="text-xs font-semibold">Top words in “{c}”</div><p className="text-xs text-muted">{w.map((x:any)=>`${x.word} (${x.count})`).join(', ')}</p></div>)}</div>}
      {r.label_correlation&&<div className="grid grid-cols-2 gap-3"><div><div className="text-xs font-semibold">Strongest link with the label</div><Mini head={['Column','r']} rows={r.label_correlation.map((x:any)=>[x.column,x.r])}/></div>{r.correlated_pairs.length>0&&<div><div className="text-xs font-semibold">Near-duplicate columns</div><Mini head={['A','B','r']} rows={r.correlated_pairs.map((x:any)=>[x.a,x.b,x.r])}/></div>}</div>}
      {r.thumbnails&&<div className="flex flex-wrap gap-2">{r.thumbnails.map((t:any,i:number)=><figure key={i} className="text-xs text-center"><img src={t.src} alt={`Sample of class ${t.label}`} className="w-20 h-20 object-cover rounded border border-line"/><figcaption>{t.label}</figcaption></figure>)}</div>}
      {r.samples&&(r.domain==='nlp'?<Mini head={['Sample','Label']} rows={r.samples.map((s:any)=>[s.text,s.label])}/>:<div className="overflow-auto"><Mini head={Object.keys(r.samples[0]||{})} rows={r.samples.map((s:any)=>Object.values(s))}/></div>)}</div>}</div>}
