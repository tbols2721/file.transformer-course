const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const Replay=require('../source/model.js');
const presets=JSON.parse(fs.readFileSync(path.join(__dirname,'../fixtures/presets.json'),'utf8'));
let checked=0;
for(const trace of presets){
  assert.equal(Replay.validate(trace),trace);
  for(let index=0;index<trace.events.length;index++){
    const event=trace.events[index],v=Replay.view(trace,index),input=event.stage==='train'?trace.training:trace.heldout;
    assert.deepEqual(v,{stage:event.stage,action:event.action,ids:event.ids,tokens:event.tokens,
      counts:['count','select'].includes(event.action)?event.counts:[],learned:event.learned,
      pair:event.pair,reason:event.reason,input,
      decoded:event.stage==='decode'&&event.action==='text'?trace.heldout.text:null});
    if(event.stage==='train')assert.equal(v.learned.length,event.rules.length);
    checked++;
  }
}
function corrupt(edit){const trace=structuredClone(presets[0]);edit(trace);assert.throws(()=>Replay.validate(trace));}
for(const edit of [t=>t.schema='v2',t=>t.max_merges=true,t=>t.events=[],t=>t.source_sha256='fake',
 t=>t.training.bytes[0]=300,t=>t.training.points[0].end=99,t=>t.training.points[0].codepoint=0xd800,
 t=>t.events[0].ids[0]=-1,t=>t.events[0].tokens[0].bytes=[0],t=>t.events[0].tokens[0].start=1,
 t=>t.events[0].counts[0].count=100,t=>t.events[0].counts[0].positions=[-1],
 t=>t.events[0].pair=[1,2],t=>t.events[0].rules=[[256,97]],
 t=>t.events[0].learned=[{rank:0,id:256,pair:[1,2],bytes:[1,2]}],
 t=>t.events[1].action='replace',t=>t.events.pop(),
 t=>{const e=t.events.find(x=>x.stage==='encode');e.rules=[];},
 t=>t.events[0].counts.push(t.events[0].counts[0]),t=>t.label='a'.repeat(81)])corrupt(edit);
assert.throws(()=>Replay.parse(' '.repeat(512001)));
assert.throws(()=>Replay.parse('{broken'));
assert.throws(()=>Replay.view(presets[0],-1));
assert.throws(()=>Replay.view(presets[0],true));
console.log(`Verified ${presets.length} Python fixtures, ${checked} projected snapshots, and malformed replay cases.`);
