export const BASE='http://127.0.0.1:8765'
export const inTauri=()=>typeof window!=='undefined'&&'__TAURI_INTERNALS__' in window
export async function api<T=any>(p:string,o?:RequestInit):Promise<T>{
  const r=await fetch(`${BASE}/api/${p}`,o);const j=await r.json().catch(()=>({}));if(!r.ok)throw new Error(j.detail||r.statusText);return j}
export const post=(p:string,b?:any)=>api(p,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b??{})})
