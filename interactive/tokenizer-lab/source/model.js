/* Structural replay validation and projection only. No BPE trainer or encoder. */
const Replay = (() => {
  const MAX_BYTES=128, MAX_RULES=12, MAX_EVENTS=160, MAX_FILE_BYTES=512000;
  const fail=message=>{throw new Error(message);};
  const integer=(n,lo,hi)=>Number.isInteger(n)&&n>=lo&&n<=hi;
  const same=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
  const array=(value,max,name)=>{if(!Array.isArray(value)||value.length>max)fail(`Invalid ${name}.`);};
  const bytes=value=>{array(value,MAX_BYTES,'byte payload');if(!value.every(n=>integer(n,0,255)))fail('Byte values must be integers from 0 to 255.');};
  const textBytes=text=>Array.from(new TextEncoder().encode(text));
  function lane(value){
    if(!value||typeof value.text!=='string')fail('Missing text lane.');
    bytes(value.bytes);array(value.points,MAX_BYTES,'code points');
    if(!same(textBytes(value.text),value.bytes))fail('Text and UTF-8 bytes disagree.');
    let offset=0,joined='';
    for(const point of value.points){
      if(!point||typeof point.text!=='string'||Array.from(point.text).length!==1)fail('Invalid code-point element.');
      if(!integer(point.codepoint,0,0x10ffff)||(point.codepoint>=0xd800&&point.codepoint<=0xdfff)||point.text.codePointAt(0)!==point.codepoint)fail('Invalid Unicode scalar value.');
      bytes(point.bytes);
      if(point.start!==offset||point.end!==offset+point.bytes.length||!same(textBytes(point.text),point.bytes))fail('Code-point byte span disagrees.');
      offset=point.end;joined+=point.text;
    }
    if(joined!==value.text||offset!==value.bytes.length)fail('Incomplete code-point lane.');
  }
  function vocabFor(rules){
    array(rules,MAX_RULES,'rules');
    const vocab=Array.from({length:256},(_,i)=>[i]),seen=new Set();
    for(const pair of rules){
      if(!Array.isArray(pair)||pair.length!==2||!pair.every(n=>integer(n,0,vocab.length-1)))fail('Rules must reference earlier ordinary IDs.');
      const key=pair.join(',');if(seen.has(key))fail('Duplicate rule.');seen.add(key);
      const size=vocab[pair[0]].length+vocab[pair[1]].length;
      if(size>MAX_BYTES)fail('Rule payload exceeds the replay limit.');
      vocab.push([...vocab[pair[0]],...vocab[pair[1]]]);
    }
    return vocab;
  }
  function validate(trace){
    if(!trace||trace.schema!=='tokenizer-build-trace-v1')fail('Unsupported trace schema.');
    if(typeof trace.label!=='string'||Array.from(trace.label).length>80)fail('Invalid trace label.');
    if(!integer(trace.max_merges,0,MAX_RULES))fail('Invalid merge budget.');
    if(typeof trace.source_sha256!=='string'||!/^[a-f0-9]{64}$/.test(trace.source_sha256))fail('Missing source digest.');
    lane(trace.training);lane(trace.heldout);array(trace.events,MAX_EVENTS,'events');
    if(trace.events.length<6)fail('Incomplete replay.');
    let previous=null,stageIndex=0,frozen=null;
    for(const event of trace.events){
      if(!event||!['train','encode','decode'].includes(event.stage))fail('Invalid stage.');
      const si=['train','encode','decode'].indexOf(event.stage);
      if(si<stageIndex||si>stageIndex+1)fail('Stages must remain in order.');stageIndex=si;
      const actions=event.stage==='decode'?['payloads','join','text']:['start','count','select','replace','stop'];
      if(!actions.includes(event.action)||typeof event.reason!=='string'||event.reason.length>120)fail('Invalid action or reason.');
      const vocab=vocabFor(event.rules),input=event.stage==='train'?trace.training:trace.heldout;
      if(event.rules.length>trace.max_merges)fail('Rules exceed the requested budget.');
      if(event.stage==='train'){
        if(previous&&previous.stage==='train'){
          const expectedLength=previous.rules.length+(event.action==='replace'?1:0);
          if(event.rules.length!==expectedLength||!same(event.rules.slice(0,previous.rules.length),previous.rules))fail('Training history changed an earlier rule.');
        }
      }else{
        if(frozen===null){if(!previous||previous.stage!=='train'||previous.action!=='stop')fail('Encoding must follow completed training.');frozen=previous.rules;}
        if(!same(event.rules,frozen))fail('Frozen rules changed.');
      }
      array(event.ids,MAX_BYTES,'token IDs');
      if(!event.ids.every(n=>integer(n,0,vocab.length-1)))fail('Unknown token ID.');
      if(!same(event.sequences,[event.ids]))fail('Replay must contain exactly one matching ID stream.');
      array(event.tokens,MAX_BYTES,'tokens');
      if(event.tokens.length!==event.ids.length)fail('Token lane length disagrees.');
      let offset=0,joined=[];
      event.tokens.forEach((token,i)=>{
        if(!token||token.id!==event.ids[i])fail('Token identity disagrees.');bytes(token.bytes);
        if(token.start!==offset||token.end!==offset+token.bytes.length||!same(token.bytes,vocab[token.id]))fail('Token payload or span disagrees.');
        offset=token.end;joined.push(...token.bytes);
      });
      if(!same(joined,input.bytes))fail('Token bytes do not reconstruct the source.');
      array(event.learned,MAX_RULES,'learned vocabulary');
      const expected=event.rules.map((pair,rank)=>({rank,id:256+rank,pair,bytes:vocab[256+rank]}));
      if(!same(event.learned,expected))fail('Rank, ID, and payload metadata disagree.');
      array(event.counts,MAX_BYTES,'pair rows');const positions=new Set(),pairs=new Set();
      for(const row of event.counts){
        if(!row||!Array.isArray(row.pair)||row.pair.length!==2||!row.pair.every(n=>integer(n,0,vocab.length-1)))fail('Invalid counted pair.');
        const key=row.pair.join(',');if(pairs.has(key))fail('Duplicate pair row.');pairs.add(key);
        array(row.positions,MAX_BYTES,'pair positions');
        if(!integer(row.count,1,MAX_BYTES)||row.count!==row.positions.length)fail('Count and positions disagree.');
        for(const position of row.positions){
          if(!integer(position,0,event.ids.length-2)||positions.has(position)||!same(event.ids.slice(position,position+2),row.pair))fail('Invalid adjacent-pair position.');positions.add(position);
        }
        const rank=event.rules.findIndex(pair=>same(pair,row.pair));
        if(row.rank!==(rank<0?null:rank))fail('Pair rank disagrees.');
      }
      if(positions.size!==Math.max(0,event.ids.length-1))fail('Pair positions are incomplete.');
      if(event.pair!==null&&(!Array.isArray(event.pair)||event.pair.length!==2||!event.pair.every(n=>integer(n,0,vocab.length-1))))fail('Invalid selected pair.');
      if(['select','replace'].includes(event.action)!==(event.pair!==null))fail('Selected pair appears at the wrong event.');
      if(!previous){if(event.stage!=='train'||event.action!=='start'||event.rules.length!==0)fail('Replay must begin before training.');}
      else if(event.stage===previous.stage){
        const allowed={start:['count','stop'],count:['select','stop'],select:['replace'],replace:['count','stop'],stop:[],payloads:['join'],join:['text'],text:[]};
        if(!allowed[previous.action].includes(event.action))fail('Event order is invalid.');
      }else if(event.stage==='encode'&&event.action!=='start'||event.stage==='decode'&&(event.action!=='payloads'||previous.action!=='stop'))fail('Invalid stage boundary.');
      previous=event;
    }
    if(previous.stage!=='decode'||previous.action!=='text')fail('Replay lacks final decoding.');
    return trace;
  }
  function parse(text){
    if(typeof text!=='string'||new TextEncoder().encode(text).length>MAX_FILE_BYTES)fail('Trace file exceeds 512,000 bytes.');
    return validate(JSON.parse(text));
  }
  function view(trace,index){
    if(!integer(index,0,trace.events.length-1))fail('Invalid replay index.');
    const event=trace.events[index],input=event.stage==='train'?trace.training:trace.heldout;
    return {stage:event.stage,action:event.action,ids:event.ids,tokens:event.tokens,
      counts:['count','select'].includes(event.action)?event.counts:[],
      learned:event.learned,pair:event.pair,reason:event.reason,input,
      decoded:event.stage==='decode'&&event.action==='text'?input.text:null};
  }
  return {validate,parse,view,MAX_FILE_BYTES};
})();
if(typeof module!=='undefined')module.exports=Replay;
