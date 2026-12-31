/* Script-level import acceptance for the shipped tokenizer-lab.html.
 *
 * The three <script> blocks of the built file (DATA, MODEL, APP) run unchanged
 * inside a Node `vm` context against a small stand-in for the DOM. The test
 * then drives the real import handler with valid, invalid, repeated, stale
 * and long-label files.
 *
 * Scope: this checks the page's script logic (state, text written to named
 * elements, enabled/disabled controls). It does NOT open a browser, so layout,
 * wrapping of long labels, the native file picker, focus and screen-reader
 * output are not observed here. tests/qa.cjs covers those and needs Playwright.
 *
 * Usage: node tests/test_import.cjs [extra-valid-trace.json ...]
 * Each extra path must be a trace written by code/tokenizer_build/trace.py.
 */
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path'),vm=require('node:vm');
const Replay=require('../source/model.js');
const html=fs.readFileSync(path.join(__dirname,'../tokenizer-lab.html'),'utf8');
const presets=JSON.parse(fs.readFileSync(path.join(__dirname,'../fixtures/presets.json'),'utf8'));
const scripts=[...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(match=>match[1]);
assert.equal(scripts.length,3,'expected DATA, MODEL and APP script blocks');
const knownIds=new Set([...html.matchAll(/\sid="([^"]+)"/g)].map(match=>match[1]));

class Element{
  constructor(tag){this.tag=tag;this.children=[];this.textContent='';this.value='';this.hidden=false;this.disabled=false;
    this.className='';this.attributes={};this.listeners={};this.files=[];
    const classes=new Set();this.classList={toggle:(name,on)=>{on?classes.add(name):classes.delete(name);},contains:name=>classes.has(name)};}
  append(...nodes){this.children.push(...nodes);}
  replaceChildren(...nodes){this.children=nodes;}
  setAttribute(name,value){this.attributes[name]=String(value);}
  removeAttribute(name){delete this.attributes[name];}
  addEventListener(type,handler){(this.listeners[type]??=[]).push(handler);}
  // Imported text must reach the page as text only. Any HTML sink fails the test.
  set innerHTML(_){throw new Error('innerHTML must not be used');}
  set outerHTML(_){throw new Error('outerHTML must not be used');}
  insertAdjacentHTML(){throw new Error('insertAdjacentHTML must not be used');}
}

function openLab(){
  const elements=new Map();
  const document={
    getElementById(id){
      if(!knownIds.has(id))throw new Error('script asked for an id that the page does not define: '+id);
      if(!elements.has(id))elements.set(id,new Element('#'+id));return elements.get(id);},
    createElement:tag=>new Element(tag),
    write(){throw new Error('document.write must not be used');}};
  const context=vm.createContext({document,TextEncoder,console,structuredClone});
  context.window=context;
  for(const source of scripts)vm.runInContext(source,context);
  const $=id=>document.getElementById(id);
  const fire=(id,type)=>Promise.all(($(id).listeners[type]||[]).map(handler=>handler()));
  const lab={$,fire,
    snapshot:()=>JSON.parse(JSON.stringify(context.TokenizerLab.snapshot())),
    position:()=>context.TokenizerLab.position(),
    click:id=>fire(id,'click'),
    choose:async value=>{$('preset').value=String(value);await fire('preset','change');},
    // A stand-in for a browser File: a size and an asynchronous text() read.
    pick:(text,options={})=>{
      const size=options.size??new TextEncoder().encode(text).length;
      const file={size,reads:0,text(){this.reads++;return options.read?options.read():Promise.resolve(text);}};
      $('import-file').value='C:\\fakepath\\trace.json';$('import-file').files=[file];
      return {file,done:fire('import-file','change')};},
    import:async(text,options)=>{const picked=lab.pick(text,options);await picked.done;return picked.file;}};
  return lab;
}
const deferred=()=>{let resolve,reject;const promise=new Promise((a,b)=>{resolve=a;reject=b;});return {promise,resolve,reject};};
const plain=value=>JSON.parse(JSON.stringify(value));
const labelled=(preset,label)=>{const trace=structuredClone(preset);trace.label=label;return trace;};
function expectShown(lab,trace,index,badge){
  assert.deepEqual(lab.snapshot(),plain(Replay.view(trace,index)));
  assert.equal(lab.position(),index);
  assert.equal(lab.$('state-badge').textContent,badge);
  assert.equal(lab.$('tokens').children.length,trace.events[index].ids.length||1);
  assert.equal(lab.$('vocab-count').textContent,'('+trace.events[index].learned.length+')');
}
function expectInteractive(lab,trace,index){
  assert.equal(lab.$('error').hidden,true);assert.equal(lab.$('error').textContent,'');
  assert.equal(lab.$('back').disabled,index===0);
  assert.equal(lab.$('step').disabled,index===trace.events.length-1);
}
function expectFrozen(lab,trace,index,badge){
  expectShown(lab,trace,index,badge);
  assert.equal(lab.$('step').disabled,true);assert.equal(lab.$('back').disabled,true);
}
const counts={valid:0,invalid:0,stale:0,labels:0};

(async()=>{
  // ---- 1. Valid imports -------------------------------------------------
  const extra=process.argv.slice(2).map(file=>fs.readFileSync(file,'utf8'));
  const validDocuments=[...presets.map(preset=>JSON.stringify(preset)),...extra];
  for(const text of validDocuments){
    const lab=openLab(),trace=JSON.parse(text);
    expectShown(lab,presets[0],0,'PYTHON-GENERATED');
    await lab.click('step');await lab.click('step');assert.equal(lab.position(),2);
    lab.$('prediction').value='my prediction';
    const file=await lab.import(text);
    assert.equal(file.reads,1);
    expectShown(lab,trace,0,'IMPORTED REPLAY');expectInteractive(lab,trace,0);
    assert.equal(lab.$('preset').value,'custom');
    assert.equal(lab.$('prediction').value,'','a new replay clears the previous prediction');
    assert.equal(lab.$('import-file').value,'','the file input is cleared so the same file can be chosen again');
    assert.equal(lab.$('import-status').textContent,'Imported: '+trace.label+'. Structural checks passed; BPE was not recomputed. Source digest '+trace.source_sha256);
    assert.equal(lab.$('input-text').textContent,JSON.stringify(trace.training.text));
    for(let index=1;index<trace.events.length;index++){
      await lab.click('step');expectShown(lab,trace,index,'IMPORTED REPLAY');expectInteractive(lab,trace,index);}
    await lab.click('step');assert.equal(lab.position(),trace.events.length-1,'Step stops at the last event');
    assert.equal(lab.$('decode-value').textContent,JSON.stringify(trace.heldout.text));
    await lab.click('reset');expectShown(lab,trace,0,'IMPORTED REPLAY');
    await lab.choose(3);expectShown(lab,presets[3],0,'PYTHON-GENERATED');
    assert.equal(lab.$('import-status').textContent,'Built-in traces are regenerated and tested against Python.');
    counts.valid++;
  }

  // ---- 2. Invalid imports ----------------------------------------------
  const base=presets[0],broken=edit=>{const trace=structuredClone(base);edit(trace);return JSON.stringify(trace);};
  const invalid=[
    ['not JSON','{bad'],['empty file',''],['JSON null','null'],['JSON array','[]'],['JSON string','"trace"'],
    ['wrong schema',JSON.stringify({schema:'wrong'})],
    ['other schema version',broken(t=>{t.schema='tokenizer-build-trace-v2';})],
    ['missing digest',broken(t=>{delete t.source_sha256;})],
    ['uppercase digest',broken(t=>{t.source_sha256=t.source_sha256.toUpperCase().replace(/[0-9]/g,'A');})],
    ['Boolean merge budget',broken(t=>{t.max_merges=true;})],
    ['no events',broken(t=>{t.events=[];})],
    ['truncated replay',broken(t=>{t.events.pop();})],
    ['too many events',broken(t=>{while(t.events.length<=160)t.events.push(t.events[t.events.length-1]);})],
    ['byte out of range',broken(t=>{t.training.bytes[0]=300;})],
    ['text and bytes disagree',broken(t=>{t.training.text+='x';})],
    ['unknown token ID',broken(t=>{t.events[0].ids[0]=9999;})],
    ['payload changed',broken(t=>{t.events[0].tokens[0].bytes=[0];})],
    ['rule added during encoding',broken(t=>{t.events.find(e=>e.stage==='encode').rules=[];})],
    ['reordered events',broken(t=>{[t.events[1],t.events[2]]=[t.events[2],t.events[1]];})],
    ['HTML instead of JSON','<!doctype html><script>alert(1)</script>'],
    ['oversized, declared by the file size',' ',{size:512001}],
    ['oversized, found after reading',' '.repeat(512001),{size:10}],
  ];
  for(const [name,text,options] of invalid){
    const lab=openLab();
    await lab.choose(2);await lab.click('step');await lab.click('step');
    lab.$('prediction').value='kept';
    const file=await lab.import(text,options);
    if(options&&options.size>512000)assert.equal(file.reads,0,name+': an oversized file is rejected before it is read');
    assert.equal(lab.$('error').hidden,false,name);
    assert.match(lab.$('error').textContent,/^Import rejected: .+ Your last valid replay is preserved and frozen\.$/,name);
    if(/oversized/.test(name))assert.match(lab.$('error').textContent,/512,000 bytes/);
    expectFrozen(lab,presets[2],2,'LAST VALID · FROZEN');
    assert.match(lab.$('status').textContent,/^Import rejected\. Last valid state is frozen/);
    await lab.click('step');await lab.click('back');assert.equal(lab.position(),2,name+': Step and Back do nothing while frozen');
    assert.equal(lab.$('prediction').value,'kept',name+': a rejected import does not clear the prediction');
    assert.notEqual(lab.$('preset').value,'custom');
    await lab.click('reset');
    expectShown(lab,presets[2],0,'PYTHON-GENERATED');expectInteractive(lab,presets[2],0);
    await lab.click('step');assert.equal(lab.position(),1,name+': Reset restores interaction');
    counts.invalid++;
  }
  { // A rejected import after an accepted one keeps the accepted import, not a preset.
    const lab=openLab(),mine=labelled(presets[4],'Mine');
    await lab.import(JSON.stringify(mine));await lab.click('step');
    await lab.import('{bad');expectFrozen(lab,mine,1,'LAST VALID · FROZEN');
    await lab.import(JSON.stringify({schema:'wrong'}));expectFrozen(lab,mine,1,'LAST VALID · FROZEN');
    assert.match(lab.$('error').textContent,/Unsupported trace schema/);
    await lab.click('reset');expectShown(lab,mine,0,'IMPORTED REPLAY');expectInteractive(lab,mine,0);
    // Choosing a preset is the other documented way out of the frozen state.
    await lab.import('{bad');await lab.choose(5);expectShown(lab,presets[5],0,'PYTHON-GENERATED');expectInteractive(lab,presets[5],0);
    // A valid import directly after a rejected one recovers without Reset.
    await lab.import('{bad');await lab.import(JSON.stringify(mine));expectShown(lab,mine,0,'IMPORTED REPLAY');expectInteractive(lab,mine,0);
    // A read that fails (for example a file removed after selection) is reported as a rejection.
    await lab.click('step');
    await lab.import('',{read:()=>Promise.reject(new Error('The file could not be read.'))});
    expectFrozen(lab,mine,1,'LAST VALID · FROZEN');assert.match(lab.$('error').textContent,/could not be read/);
    // Closing the file picker without a file changes nothing.
    await lab.click('reset');await lab.click('step');lab.$('import-file').files=[];await lab.fire('import-file','change');
    expectShown(lab,mine,1,'IMPORTED REPLAY');expectInteractive(lab,mine,1);
    counts.invalid+=6;
  }

  // ---- 3. Repeated and stale imports -----------------------------------
  const first=labelled(presets[1],'First export'),second=labelled(presets[6],'Second export');
  { // The same file twice, then a different file: the latest accepted import is shown from event 0.
    const lab=openLab();
    await lab.import(JSON.stringify(first));await lab.click('step');await lab.click('step');
    await lab.import(JSON.stringify(first));expectShown(lab,first,0,'IMPORTED REPLAY');
    await lab.click('step');await lab.import(JSON.stringify(second));expectShown(lab,second,0,'IMPORTED REPLAY');
    assert.match(lab.$('import-status').textContent,/^Imported: Second export\./);
    await lab.import(JSON.stringify(first));expectShown(lab,first,0,'IMPORTED REPLAY');
    assert.match(lab.$('import-status').textContent,/^Imported: First export\./);
    counts.stale+=4;
  }
  for(const cancel of ['preset','reset']){ // A pending read is cancelled by a preset change or by Reset.
    for(const late of ['valid','invalid','failed']){
      const lab=openLab(),read=deferred();
      await lab.choose(2);await lab.click('step');
      const pending=lab.pick('',{read:()=>read.promise});
      expectFrozen(lab,presets[2],1,'IMPORT PENDING · FROZEN');
      assert.match(lab.$('status').textContent,/^Reading import\. Last valid state is frozen/);
      await lab.click('step');assert.equal(lab.position(),1,'Step does nothing while a read is pending');
      const shown=cancel==='preset'?presets[7]:presets[2];
      if(cancel==='preset')await lab.choose(7);else await lab.click('reset');
      expectShown(lab,shown,0,'PYTHON-GENERATED');expectInteractive(lab,shown,0);
      await lab.click('step');
      if(late==='valid')read.resolve(JSON.stringify(first));else if(late==='invalid')read.resolve('{bad');else read.reject(new Error('gone'));
      await pending.done;
      expectShown(lab,shown,1,'PYTHON-GENERATED');expectInteractive(lab,shown,1);
      assert.notEqual(lab.$('preset').value,'custom');
      assert.doesNotMatch(lab.$('import-status').textContent,/First export/);
      counts.stale++;
    }
  }
  for(const late of ['valid','invalid','failed']){ // A slow first read that finishes after a second import is ignored.
    for(const newer of ['valid','invalid']){
      const lab=openLab(),read=deferred();
      await lab.import(JSON.stringify(second));await lab.click('step');
      const slow=lab.pick('',{read:()=>read.promise});
      expectFrozen(lab,second,1,'IMPORT PENDING · FROZEN');
      await lab.import(newer==='valid'?JSON.stringify(first):'{bad');
      const check=async()=>{
        if(newer==='valid'){expectShown(lab,first,0,'IMPORTED REPLAY');expectInteractive(lab,first,0);
          assert.match(lab.$('import-status').textContent,/^Imported: First export\./);}
        else{expectFrozen(lab,second,1,'LAST VALID · FROZEN');assert.equal(lab.$('error').hidden,false);
          assert.match(lab.$('import-status').textContent,/^Imported: Second export\./);}};
      await check();
      if(late==='valid')read.resolve(JSON.stringify(labelled(presets[8],'Stale export')));
      else if(late==='invalid')read.resolve(JSON.stringify({schema:'wrong'}));else read.reject(new Error('gone'));
      await slow.done;await check();
      assert.doesNotMatch(lab.$('import-status').textContent,/Stale export/);
      assert.doesNotMatch(lab.$('error').textContent,/Unsupported trace schema|gone/);
      counts.stale++;
    }
  }
  { // Two reads pending at once, finishing in the opposite order: only the later selection counts.
    const lab=openLab(),a=deferred(),b=deferred();
    const older=lab.pick('',{read:()=>a.promise}),newer=lab.pick('',{read:()=>b.promise});
    expectFrozen(lab,presets[0],0,'IMPORT PENDING · FROZEN');
    a.resolve(JSON.stringify(first));await older.done;
    assert.equal(lab.$('state-badge').textContent,'IMPORT PENDING · FROZEN','the older read does not end the newer wait');
    assert.deepEqual(lab.snapshot(),plain(Replay.view(presets[0],0)));
    b.resolve(JSON.stringify(second));await newer.done;
    expectShown(lab,second,0,'IMPORTED REPLAY');expectInteractive(lab,second,0);
    counts.stale++;
  }

  // ---- 4. Long and hostile labels --------------------------------------
  const markup='<img src=x onerror=alert(1)></script><b>';
  const accepted=[
    ['empty label',''],['80 ASCII characters','L'.repeat(80)],['80 characters with no break opportunity','W'.repeat(79)+'!'],
    ['80 code points outside the Basic Multilingual Plane (160 UTF-16 units)','🐙'.repeat(80)],
    ['80 three-byte characters','界'.repeat(80)],['80 combining marks','e'+'\u0301'.repeat(79)],
    ['markup-like text',markup],['markup-like text padded to 80',markup.padEnd(80,'&')],
    ['line breaks and tabs','line one\nline two\ttabbed'],['right-to-left override','\u202eabc'],
  ];
  for(const [name,label] of accepted){
    assert.ok(Array.from(label).length<=80,name);
    const lab=openLab(),trace=labelled(base,label);
    await lab.import(JSON.stringify(trace));
    expectShown(lab,trace,0,'IMPORTED REPLAY');expectInteractive(lab,trace,0);
    assert.equal(lab.$('import-status').textContent,'Imported: '+label+'. Structural checks passed; BPE was not recomputed. Source digest '+trace.source_sha256,name);
    const options=lab.$('preset').children;
    assert.equal(options.length,presets.length+1);
    assert.equal(options[options.length-1].textContent,'Imported Python replay',name+': the menu entry is fixed text, not the imported label');
    assert.deepEqual(options.slice(0,-1).map(option=>option.textContent),presets.map(preset=>preset.label));
    counts.labels++;
  }
  const rejected=[
    ['81 ASCII characters','L'.repeat(81)],['81 code points outside the Basic Multilingual Plane','🐙'.repeat(81)],
    ['100,000 characters','L'.repeat(100000)],['number',7],['null',null],['array',['a']],['object',{text:'a'}],
  ];
  for(const [name,label] of rejected){
    const lab=openLab(),trace=structuredClone(base);trace.label=label;
    await lab.click('step');await lab.import(JSON.stringify(trace));
    assert.equal(lab.$('error').textContent,'Import rejected: Invalid trace label. Your last valid replay is preserved and frozen.',name);
    expectFrozen(lab,base,1,'LAST VALID · FROZEN');
    assert.equal(lab.$('import-status').textContent,'',name+': a rejected label is never written to the page');
    counts.labels++;
  }
  { const lab=openLab(),trace=structuredClone(base);delete trace.label;
    await lab.import(JSON.stringify(trace));assert.match(lab.$('error').textContent,/Invalid trace label/);counts.labels++; }

  console.log(`Import script checks passed: ${counts.valid} valid, ${counts.invalid} invalid, ${counts.stale} repeated or stale, ${counts.labels} label cases. `+
    'Script logic only: no browser was opened, so layout and rendering were not observed.');
})().catch(error=>{console.error(error);process.exit(1);});
