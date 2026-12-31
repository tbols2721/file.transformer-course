const assert=require('node:assert/strict'),{execFileSync}=require('node:child_process'),path=require('node:path');
const M=require('../source/model.js');
const py=JSON.parse(execFileSync(process.env.PYTHON||'python3',[path.join(__dirname,'python_fixtures.py')],{encoding:'utf8'}));let checks=0;
function treePreset(n){let t=structuredClone(M.sample);if(n===1)t.children[0].children[1].value=4;if(n===2)t.children[1].children.push({name:'G',value:4,children:[]});if(n===3)t.children.shift();if(n===4)t={name:'Z',value:7,children:[]};return t;}
for(const f of py.fixtures){const t=M.trace(f.kind,f.kind==='trees'?0:f.n,f.mode,treePreset(f.n));assert.equal(t.result,f.result);assert.equal(t.calls,f.calls);assert.equal(t.maxDepth,f.maxDepth);assert.equal(t.hits,f.hits);assert.equal(t.misses,f.misses);
 const events=t.events.filter(e=>['enter','return'].includes(e.phase)).map(e=>e.phase==='enter'?{phase:e.phase,id:e.id,k:t.nodes[e.id].k,stack:e.stack.map(x=>x.id),calls:e.calls}:{phase:e.phase,id:e.id,value:e.value,stack:e.stack.map(x=>x.id),calls:e.calls});assert.deepEqual(events,f.events,JSON.stringify([f.kind,f.n,f.mode]));if(f.cache)assert.deepEqual(t.events.at(-1).cache,f.cache);
 let stack=[],lastCalls=0;for(const e of t.events){if(e.phase==='enter')stack.push(e.id);if(e.phase==='return')assert.equal(stack.pop(),e.id);assert.deepEqual(e.stack.map(x=>x.id),stack);assert.ok(e.calls>=lastCalls);lastCalls=e.calls;}
 assert.equal(stack.length,0);assert.equal(t.events.filter(x=>x.phase==='enter').length,t.calls);assert.equal(t.events.filter(x=>x.phase==='return').length,t.calls);checks++;
}
assert.deepEqual(Array.from({length:9},(_,n)=>M.trace('definitions',n).result),[0,1,3,6,10,15,21,28,36]);assert.deepEqual(Array.from({length:9},(_,n)=>M.trace('frames',n).result),[1,1,2,6,24,120,720,5040,40320]);assert.deepEqual(Array.from({length:9},(_,n)=>M.trace('branching',n,'naive').calls),[1,1,3,5,9,15,25,41,67]);assert.deepEqual(Array.from({length:9},(_,n)=>M.trace('branching',n,'memo').calls),[1,1,3,5,7,9,11,13,15]);
const memo=M.trace('branching',5,'memo');assert.equal(memo.hits,5);assert.deepEqual(memo.events.filter(e=>e.phase==='store').map(e=>[memo.nodes[e.id].k,e.value]),[[2,1],[3,2],[4,3],[5,5]]);assert.equal(M.trace('branching',5,'warm').hits,1);
assert.deepEqual(M.trace('iteration',4,'iterative').events.filter(e=>e.phase==='loop').map(e=>[e.remaining,e.total]),[[4,0],[3,4],[2,7],[1,9],[0,10]]);
for(let n=0;n<=8;n++)for(const e of M.trace('iteration',n,'iterative').events)assert.equal(e.total+e.remaining*(e.remaining+1)/2,n*(n+1)/2);
for(const n of [-1,1.2,NaN,Infinity,9,'',null])assert.throws(()=>M.trace('definitions',n));let cycle={name:'X',value:1,children:[]};cycle.children=[cycle];assert.throws(()=>M.validateTree(cycle));const shared={name:'X',value:1,children:[]};assert.throws(()=>M.validateTree({name:'R',value:1,children:[shared,shared]}));for(const n of [-1,21,1.5,NaN])assert.throws(()=>M.validateTree({name:'R',value:n,children:[]}));
// Arithmetic counters are operations, independent of animation event count.
for(const f of py.fixtures){const t=M.trace(f.kind,f.kind==='trees'?0:f.n,f.mode,treePreset(f.n));
 const expectedAdds=f.kind==='frames'?0:f.kind==='trees'?f.calls-1:f.kind==='branching'?(f.mode==='naive'?(f.calls-1)/2:f.mode==='warm'?0:Math.max(0,f.n-1)):f.n;
 assert.equal(t.adds,expectedAdds);assert.equal(t.multiplies,f.kind==='frames'?f.n:0);assert.equal(t.iterations,f.mode==='iterative'?f.n:0);
 let adds=0,multiplies=0,iterations=0;for(const e of t.events){if(e.phase==='combine'){if(f.kind==='frames')multiplies++;else adds++;}if(e.phase==='loop'&&e.value!==null){adds++;iterations++;}assert.equal(e.adds,adds);assert.equal(e.multiplies,multiplies);assert.equal(e.iterations,iterations);}
}
// An enter snapshot precedes the lookup decision. Only absent lookups are misses.
for(const mode of ['memo','warm'])for(let n=0;n<=8;n++){const t=M.trace('branching',n,mode);let hits=0,misses=0;
 for(const e of t.events){if(e.phase==='hit'){assert.ok(Object.hasOwn(e.cache,t.nodes[e.id].k));hits++;}if(e.phase==='miss'){assert.ok(!Object.hasOwn(e.cache,t.nodes[e.id].k));misses++;}assert.equal(e.hits,hits);assert.equal(e.misses,misses);assert.ok(e.calls-e.hits-e.misses===0||e.calls-e.hits-e.misses===1);}
 if(mode==='warm'||n<2){assert.ok(t.events.every(e=>e.misses===0));assert.equal(t.events[1].calls,1);assert.equal(t.events[1].hits,0);assert.equal(t.events[1].misses,0);assert.equal(t.events[2].hits,1);assert.equal(t.events[2].misses,0);}
}
assert.equal(memo.misses,4);assert.deepEqual(memo.events.filter(e=>e.phase==='miss').map(e=>memo.nodes[e.id].k),[5,4,3,2]);

console.log(`PASS ${checks} actual Python/model call-return comparisons, all bounds, counters, cache decisions at every snapshot, arithmetic counters, cache stores, loop invariants and balanced snapshots\nPython: ${py.python}\nDisplayed outputs: ${JSON.stringify(py.outputs)}`);
