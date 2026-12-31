/* Transparent model of the Python shown below, never a Python interpreter. */
(function(root){
const sample={name:'A',value:2,children:[{name:'B',value:3,children:[{name:'D',value:7,children:[]},{name:'E',value:11,children:[]}]},{name:'C',value:5,children:[{name:'F',value:13,children:[]}]}]};
function valid(n,max=8){if(!Number.isInteger(n)||n<0||n>max)throw new RangeError(`Use an integer from 0 to ${max}.`);}
function validateTree(tree){let count=0;const seen=new Set();function walk(t,d){if(!t||seen.has(t)||d>4||++count>12)throw new RangeError('Use a finite tree of 1–12 distinct nodes, at most 4 active levels.');seen.add(t);valid(t.value,20);if(typeof t.name!=='string'||!Array.isArray(t.children))throw new RangeError('Each node needs a name, weight and ordered children.');t.children.forEach(c=>walk(c,d+1));}walk(tree,1);return count;}
function trace(kind,n,mode='recursive',tree=sample){if(kind==='trees')validateTree(tree);else valid(n);
 const events=[],stack=[],cache=kind==='branching'?{0:0,1:1}:{},nodes=[];let calls=0,hits=0,misses=0,adds=0,multiplies=0,iterations=0,maxDepth=0,total=0,remaining=n;
 const emit=(phase,label,value=null,id=null)=>events.push({phase,label,value,id,stack:stack.map(x=>({...x})),calls,hits,misses,adds,multiplies,iterations,maxDepth,total,remaining,cache:{...cache}});
 const enter=(label,k,parent)=>{const id=nodes.length;nodes.push({id,parent,k,label});calls++;stack.push({label,id,k});maxDepth=Math.max(maxDepth,stack.length);emit('enter',`Enter ${label} · call ${id+1}`,null,id);return id;};
 const leave=(id,v)=>{if(stack.at(-1).id!==id)throw Error('Unbalanced frames');stack.pop();emit('return',`Return ${v} from call ${id+1}`,v,id);return v;};
 const run=(k,parent=null)=>{const name=kind==='branching'?'fib':kind==='frames'?'factorial':'triangle',id=enter(`${name}(${k})`,k,parent);let v;
 const cached=kind==='branching'&&mode!=='naive'&&Object.hasOwn(cache,k);
 if(kind==='branching'&&mode!=='naive'&&!cached){misses++;emit('miss',`Cache has no fib(${k}); compute it`,null,id);}
 if(cached){hits++;v=cache[k];emit('hit',`Reuse fib(${k}) = ${v}`,v,id);}
 else if(k<=(kind==='branching'?1:0)){v=kind==='frames'?1:k;emit('base',`Base case gives ${v}`,v,id);}
 else{const a=run(k-1,id),b=kind==='branching'?run(k-2,id):k;v=kind==='frames'?b*a:b+a;if(kind==='frames')multiplies++;else adds++;emit('combine',`${kind==='branching'?a:b} ${kind==='frames'?'×':'+'} ${kind==='branching'?b:a} = ${v}`,v,id);if(kind==='branching'&&mode!=='naive'){cache[k]=v;emit('store',`Store fib(${k}) = ${v}`,v,id);}}
 return leave(id,v);};
 emit('start',kind==='branching'?'Start with seeded cache {0: 0, 1: 1}':'Before the first call');let result;
 if(kind==='iteration'&&mode==='iterative'){const id=enter(`triangle_loop(${n})`,n,null);emit('loop','Start total = 0');while(remaining>0){const old=total,k=remaining;total+=remaining;remaining--;iterations++;adds++;emit('loop',`${old} + ${k} = ${total}; remaining = ${remaining}`,total,id);}result=leave(id,total);}
 else if(kind==='trees'){function visit(t,parent=null){const id=enter(t.name,t.name,parent);let subtotal=t.value;emit('weight',`${t.name} starts with weight ${subtotal}`,subtotal,id);for(const c of t.children){const a=visit(c,id),old=subtotal;subtotal+=a;adds++;emit('combine',`${t.name}: ${old} + ${a} = ${subtotal}`,subtotal,id);}if(!t.children.length)emit('base',`${t.name} is a leaf: empty child sum is 0`,subtotal,id);return leave(id,subtotal);}result=visit(tree);}
 else{if(kind==='branching'&&mode==='warm'){function fill(k){if(!Object.hasOwn(cache,k))cache[k]=fill(k-1)+fill(k-2);return cache[k];}fill(n);events.length=0;emit('start','Warm cache prepared by an uncounted run of this same input');}result=run(n);}
 return {events,nodes,result,calls,hits,misses,adds,multiplies,iterations,maxDepth};
}
const api={trace,valid,validateTree,sample};if(typeof module!=='undefined')module.exports=api;root.RecursionModel=api;
})(typeof globalThis!=='undefined'?globalThis:this);
