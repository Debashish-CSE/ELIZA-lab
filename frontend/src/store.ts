import {create} from 'zustand'
import {Node,Edge,Connection,NodeChange,EdgeChange,applyNodeChanges,applyEdgeChanges,addEdge,MarkerType} from '@xyflow/react'
import {api} from './api'
export type Param={type:string;default:any;help:string;choices?:string[]}
export type Item={label:string;help:string;params:Record<string,Param>;grid?:any;kind?:string}
export type Cat=Record<string,{label:string;preprocess:Record<string,Item>;features:Record<string,Item>;models:Record<string,Item>}>
export const defs=(i:Item)=>Object.fromEntries(Object.entries(i.params).map(([k,p])=>[k,p.default]))
const E=(s:string,t:string):Edge=>({id:`${s}-${t}`,source:s,target:t,animated:true,markerEnd:{type:MarkerType.ArrowClosed}})

export function build(cat:Cat,domain:string,spec:any={}){
  const nodes:Node[]=[],edges:Edge[]=[],c=cat[domain]
  nodes.push({id:'ds',type:'step',position:{x:0,y:0},data:{kind:'dataset',label:'Dataset',trainId:spec.train_id||'',testId:spec.test_id||'',testSize:spec.test_size??0.2,seed:spec.seed??42,protocol:{type:spec.protocol?.type||'holdout',k:spec.protocol?.k||5,n_seeds:spec.protocol?.n_seeds||5}}})
  let prev='ds',x=1;const feats:string[]=[]
  ;(spec.preprocess||[]).forEach((s:any,i:number)=>{const it=c.preprocess[s.name];if(!it)return;const id=`p${i}`
    nodes.push({id,type:'step',position:{x:0,y:110*x++},data:{kind:'pre',name:s.name,label:it.label,params:{...defs(it),...s.params}}});edges.push(E(prev,id));prev=id})
  ;(spec.features||[]).forEach((s:any,i:number)=>{const it=c.features[s.name];if(!it)return;const id=`f${i}`
    nodes.push({id,type:'step',position:{x:(feats.length-((spec.features.length-1)/2))*210,y:110*x},data:{kind:'feat',name:s.name,label:it.label,params:{...defs(it),...s.params}}});edges.push(E(prev,id));feats.push(id)})
  if(feats.length)x++
  const mn=c.models[spec.model?.name]?spec.model.name:Object.keys(c.models)[0],mi=c.models[mn]
  const g=spec.hpo?.grid&&Object.keys(spec.hpo.grid).length?spec.hpo.grid:mi.grid
  nodes.push({id:'model',type:'step',position:{x:0,y:110*x},data:{kind:'model',saveModel:!!spec.save_model,name:mn,label:mi.label,params:{...defs(mi),...spec.model?.params},
    hpo:{method:spec.hpo?.method||'none',cv:spec.hpo?.cv||3,n_iter:spec.hpo?.n_iter||10,grid:JSON.stringify(g)}}})
  if(feats.length&&mi.kind!=='transformer')feats.forEach(f=>edges.push(E(f,'model')));else edges.push(E(prev,'model'))
  return {nodes,edges}
}
export function compile(domain:string,nodes:Node[],edges:Edge[],strict=true){
  const seen=new Set(['ds']),order:string[]=[];let q=['ds']
  while(q.length){const c=q.shift()!;edges.filter(e=>e.source===c).forEach(e=>{if(!seen.has(e.target)){seen.add(e.target);order.push(e.target);q.push(e.target)}})}
  const rest=nodes.filter(n=>n.id!=='ds'&&!seen.has(n.id)).sort((a,b)=>a.position.y-b.position.y||a.position.x-b.position.x)
  if(strict&&rest.length)throw new Error('Unconnected nodes: '+rest.map(n=>n.data.label).join(', ')+'. Drag from a node handle to connect.')
  const by=new Map(nodes.map(n=>[n.id,n])),all=[...order,...rest.map(n=>n.id)].map(i=>by.get(i)!).filter(Boolean)
  const ds:any=by.get("ds")!.data,m:any=all.find(n=>n.data.kind==="model")!.data
  let grid={};try{grid=JSON.parse(m.hpo.grid||'{}')}catch{throw new Error('Search grid is not valid JSON')}
  return {domain,save_model:!!m.saveModel,train_id:ds.trainId,test_id:ds.testId||null,test_size:+ds.testSize,seed:+ds.seed,protocol:ds.protocol.type==='holdout'?{type:'holdout'}:{type:ds.protocol.type,k:+ds.protocol.k,n_seeds:+ds.protocol.n_seeds},
    preprocess:all.filter(n=>n.data.kind==='pre').map(n=>({name:n.data.name,params:n.data.params})),
    features:all.filter(n=>n.data.kind==='feat').map(n=>({name:n.data.name,params:n.data.params})),
    model:{name:m.name,params:m.params},hpo:{method:m.hpo.method,cv:+m.hpo.cv,n_iter:+m.hpo.n_iter,grid}}
}
type S={runLimit:number;moreRuns:()=>Promise<void>
  refreshCatalog:()=>Promise<void>
  projects:any[];project:string;run:any;setProject:(p:string)=>void;loadProjects:()=>Promise<void>;applySpec:(p:any)=>void
  cat:Cat|null;domain:string;nodes:Node[];edges:Edge[];sel:string|null;tab:string;datasets:any[];runs:any[];chatOpen:boolean;tour:boolean;runTick:number;runDone:number;theme:string;analysis:string;toggleTheme:()=>void
  init:()=>Promise<void>;setDomain:(d:string)=>void;add:(kind:'pre'|'feat',name:string)=>void;remove:(id:string)=>void;patchNode:(id:string,d:any)=>void
  onNodes:(c:NodeChange[])=>void;onEdges:(c:EdgeChange[])=>void;onConnect:(c:Connection)=>void;loadSpec:(s:any)=>void;patchSpec:(p:any)=>void
  loadDatasets:()=>Promise<void>;loadRuns:()=>Promise<void>}
export const useStore=create<S>((set,get)=>({
  cat:null,runLimit:300,projects:[],project:localStorage.getItem('project')||'',run:null,domain:'nlp',
  setProject:p=>{localStorage.setItem('project',p);set({project:p})},loadProjects:async()=>set({projects:await api('projects')}),
  applySpec:p=>{const s=get(),cur=compile(s.domain,s.nodes,s.edges,false);set({sel:'model',...build(s.cat!,s.domain,{...cur,...p})})},
  nodes:[],edges:[],sel:null,tab:'workflow',datasets:[],runs:[],chatOpen:false,runTick:0,runDone:0,analysis:'none',theme:document.documentElement.classList.contains('dark')?'dark':'light',toggleTheme:()=>set(s=>{const t=s.theme==='dark'?'light':'dark';localStorage.theme=t;document.documentElement.classList.toggle('dark',t==='dark');return{theme:t}}),tour:!localStorage.getItem('tour'),
  refreshCatalog:async()=>set({cat:await api('catalog')}),
  init:async()=>{const cat=await api('catalog');set({cat,...build(cat,'nlp')});await get().loadDatasets();await get().loadRuns();await get().loadProjects()},
  setDomain:d=>set(s=>({domain:d,sel:null,...build(s.cat!,d)})),
  add:(kind,name)=>{const s=get(),sp=compile(s.domain,s.nodes,s.edges,false);(kind==='pre'?sp.preprocess:sp.features).push({name,params:{}});set({...build(s.cat!,s.domain,sp),sel:null})},
  remove:id=>{const s=get(),sp=compile(s.domain,s.nodes.filter(n=>n.id!==id),s.edges.filter(e=>e.source!==id&&e.target!==id),false);set({...build(s.cat!,s.domain,sp),sel:null})},
  patchNode:(id,d)=>set(s=>({nodes:s.nodes.map(n=>n.id===id?{...n,data:{...n.data,...d}}:n)})),
  onNodes:c=>set(s=>({nodes:applyNodeChanges(c,s.nodes)})),onEdges:c=>set(s=>({edges:applyEdgeChanges(c,s.edges)})),
  onConnect:c=>set(s=>({edges:addEdge({...c,animated:true,markerEnd:{type:MarkerType.ArrowClosed}},s.edges)})),
  loadSpec:sp=>{const s=get();set({domain:sp.domain,tab:'workflow',sel:null,analysis:sp.analysis||'none',...build(s.cat!,sp.domain,sp)})},
  patchSpec:p=>{const s=get(),sp:any=compile(s.domain,s.nodes,s.edges,false),mk=(a:string[])=>a.map(name=>({name,params:{}}))
    if(p.preprocess)sp.preprocess=mk(p.preprocess);if(p.features)sp.features=mk(p.features);if(p.model)sp.model={name:p.model,params:{}};if(p.hpo)sp.hpo={...sp.hpo,method:p.hpo,grid:{}}
    if(p.protocol)sp.protocol=p.protocol
    if(p.model_params)sp.model={...sp.model,params:{...sp.model.params,...p.model_params}}
    set({...build(s.cat!,s.domain,sp),...(p.analysis?{analysis:p.analysis}:{}),...(p.run?{tab:'workflow',runTick:s.runTick+1}:{})})},
  loadDatasets:async()=>set({datasets:await api('datasets')}),
  loadRuns:async()=>set({runs:await api('runs?limit='+get().runLimit)}),
  moreRuns:async()=>{set({runLimit:get().runLimit+300});await get().loadRuns()},
}))
