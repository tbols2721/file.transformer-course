(() => {
  'use strict';
  const $=id=>document.getElementById(id),hex=values=>values.map(x=>x.toString(16).padStart(2,'0')).join(' ');
  const readable=text=>JSON.stringify(text),same=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
  let trace=Replay.validate(DATA.presets[0]),index=0,invalid=false,loading=false,epoch=0,imported=false;
  const descriptions={
    'train/start':['Start with individual bytes','The training text becomes one ID per UTF-8 byte. No pair counts or learned rules have been revealed.','The base vocabulary already covers all byte values. A token is an ID together with the byte payload that the vocabulary assigns to it. Spaces and line breaks are data.'],
    'train/count':['Count adjacent pairs','Look at every neighbouring pair, including overlapping occurrences. Rows are ordered by frequency, then ascending integer pair.','Counting is a measurement of positions. In aaaa the aa windows start at positions 0, 1 and 2. A later replacement cannot consume the middle a twice.'],
    'train/select':['Choose one pair','The selected pair has the largest count. A tie goes to the smaller integer pair. This event does not change the IDs yet.','This course deliberately uses an explicit lexicographic tie rule: compare the left ID first, then the right. The choice is deterministic and differs from Chapter 14’s first-seen tie convention.'],
    'train/replace':['Replace without overlap','Scan left to right. A match consumes two old IDs and emits one new ID. Its payload concatenates the two old payloads.','The new ID is 256 plus this rule’s rank. Rank says when the rule was learned; ID names a vocabulary entry. A leftover unmatched token is copied. Token boundaries change; bytes do not.'],
    'train/stop':['Freeze the learned vocabulary','Training has stopped. The rules now remain fixed for the held-out input.','The budget is a maximum, not a promised number of merges. This teaching trainer also stops when no adjacent pair exists or no pair occurs at least twice. It does not learn a one-off pair.'],
    'encode/start':['Start new text with frozen rules','The held-out text becomes byte IDs. Training has finished: encoding cannot add vocabulary entries.','Unseen characters still become known byte IDs. They may require more tokens because the training corpus did not supply useful merges. Full byte coverage does not imply equal token efficiency across languages.'],
    'encode/count':['Find learned pairs that are present','The table records counts, but selection now uses the smallest learned rank. Unlearned pairs are ineligible.','Rank 0 wins over rank 1 even when rank 1’s pair occurs more often in this input. Recounting is useful to locate pairs; their new frequency does not retrain the model.'],
    'encode/select':['Apply the earliest learned rule','The selected pair has the smallest frozen rank among the learned pairs currently present.','The rule creates the same ID and payload that training assigned to it. A higher-frequency unlearned pair cannot create a new rule.'],
    'encode/replace':['Merge using the fixed vocabulary','Replace all non-overlapping matches of the selected pair. The rules table remains unchanged.','Reinspect the new sequence after each replacement. Combining two tokens can expose another learned pair. Each successful pass shortens the ID list, so this loop terminates.'],
    'encode/stop':['Encoding is complete','No learned pair remains adjacent. These IDs are ready for byte reconstruction.','This is the segmentation prescribed by the frozen rule order, not a claim that it uses the fewest possible tokens. Decoding different legal segmentations can yield the same text.'],
    'decode/payloads':['Look up each byte payload','Each token ID retrieves bytes from the vocabulary. A payload need not be valid UTF-8 by itself.','The first byte of é is c3 and its second byte is a9. Neither is a complete encoded character alone. Keeping raw bytes avoids inventing replacement characters.'],
    'decode/join':['Concatenate the bytes','Join the payloads in ID order, without separators. Only now is the complete byte sequence available.','Concatenation reverses each merge because the new payload was defined as the old left payload followed by the old right payload. This invariant proves byte preservation at every step.'],
    'decode/text':['Interpret the complete UTF-8 sequence','Decode all reconstructed bytes with strict UTF-8. The original held-out string is restored.','A round trip from valid text succeeds. An arbitrary ID sequence can still contain invalid UTF-8, even if each ID exists. Strict decoding raises an error instead of silently changing the data.']
  };
  DATA.presets.forEach((preset,i)=>{const option=document.createElement('option');option.value=String(i);option.textContent=preset.label;$('preset').append(option);});
  const customOption=document.createElement('option');customOption.value='custom';customOption.textContent='Imported Python replay';customOption.disabled=true;$('preset').append(customOption);
  function element(tag,text,className){const node=document.createElement(tag);if(text!==undefined)node.textContent=text;if(className)node.className=className;return node;}
  function tile(parent,title,detail,note,kind){const node=element('div',undefined,'tile '+kind);node.append(element('strong',title),element('span',detail),element('small',note));parent.append(node);return node;}
  function clear(id){$(id).replaceChildren();return $(id);}
  function render(){
    const v=Replay.view(trace,index),description=descriptions[v.stage+'/'+v.action];
    for(const stage of ['train','encode','decode']){
      $('stage-'+stage).classList.toggle('active',v.stage===stage);
      if(v.stage===stage)$('stage-'+stage).setAttribute('aria-current','step');else $('stage-'+stage).removeAttribute('aria-current');
    }
    $('event-number').textContent='Event '+index;
    $('stage-label').textContent={train:'01 / LEARN FROM A CORPUS',encode:'02 / USE THE FROZEN RULES',decode:'03 / RECONSTRUCT THE TEXT'}[v.stage];
    $('trace-title').textContent=description[0];$('event-description').textContent=description[1]+(v.reason?' Stop reason: '+v.reason+'.':'');
    $('state-badge').textContent=loading?'IMPORT PENDING · FROZEN':invalid?'LAST VALID · FROZEN':imported?'IMPORTED REPLAY':'PYTHON-GENERATED';
    $('input-label').textContent=v.stage==='train'?'Training record · weight 1':'Held-out input · vocabulary frozen';
    $('input-text').textContent=readable(v.input.text);
    $('input-meta').textContent=v.input.points.length+' Python elements · '+v.input.bytes.length+' UTF-8 bytes · '+v.ids.length+' current tokens';
    const points=clear('points'),bytes=clear('bytes'),tokens=clear('tokens');
    v.input.points.forEach(point=>tile(points,readable(point.text),'U+'+point.codepoint.toString(16).toUpperCase().padStart(4,'0'),'bytes ['+point.start+', '+point.end+')','point'));
    v.input.bytes.forEach((byte,i)=>tile(bytes,String(byte),hex([byte]),'offset '+i,'byte'));
    const selected=new Set();
    if(v.action==='select')for(const row of v.counts)if(same(row.pair,v.pair))for(const position of row.positions){selected.add(position);selected.add(position+1);}
    const chosenRow=v.counts.find(row=>same(row.pair,v.pair));
    $('occurrences').hidden=!chosenRow;
    $('occurrences').textContent=chosenRow?'Selected pair windows at current token positions: '+chosenRow.positions.map(position=>'['+position+', '+(position+1)+']').join('  ')+'. Shared positions show overlap.':'';
    v.tokens.forEach((token,i)=>tile(tokens,'ID '+token.id,hex(token.bytes),'bytes ['+token.start+', '+token.end+')','token'+(selected.has(i)?' selected':'')));
    if(!v.ids.length){for(const lane of [points,bytes,tokens])lane.append(element('p','Empty sequence — no elements.','scope'));}
    $('decision').hidden=!['count','select'].includes(v.action);
    $('decision-title').textContent=v.stage==='train'?'Adjacent occurrences, including overlap':'Present pairs, ordered by frozen rank';
    $('decision-rule').textContent=v.stage==='train'?'Choose maximum frequency, then the smallest pair of integer IDs. Start positions refer to the current token lane.':'Choose the smallest learned rank. A dash means that no rule was learned for this pair.';
    const countBody=clear('counts');
    for(const row of v.counts){const tr=element('tr',undefined,same(row.pair,v.pair)?'chosen':'');for(const text of ['('+row.pair.join(', ')+')',String(row.count),row.positions.join(', '),row.rank===null?'—':String(row.rank)])tr.append(element('td',text));countBody.append(tr);}
    if(!v.counts.length){const tr=element('tr'),td=element('td','No adjacent pairs.');td.colSpan=4;tr.append(td);countBody.append(tr);}
    $('decode-panel').hidden=v.stage!=='decode';$('decode-title').textContent={payloads:'Payloads (hex), one per token',join:'Complete byte sequence (hex)',text:'Strict UTF-8 result'}[v.action]||'';
    $('decode-value').textContent=v.action==='payloads'?JSON.stringify(v.tokens.map(token=>hex(token.bytes))):v.action==='join'?hex(v.input.bytes):v.decoded===null?'':readable(v.decoded);
    $('back').disabled=loading||invalid||index===0;$('step').disabled=loading||invalid||index===trace.events.length-1;
    $('status').textContent=loading?'Reading import. Last valid state is frozen; reset or choose an example to cancel.':invalid?'Import rejected. Last valid state is frozen; reset or choose an example.':'Event '+index+'. '+description[0]+'. '+(index===trace.events.length-1?'Replay complete. Back revisits earlier states.':'Step advances one event.');
    $('explanation').textContent=description[2];
    const rules=clear('rules');
    for(const row of v.learned){const tr=element('tr');for(const text of [String(row.rank),String(row.id),'('+row.pair.join(', ')+')',hex(row.bytes)])tr.append(element('td',text));rules.append(tr);}
    $('vocab-count').textContent='('+v.learned.length+')';
    $('text-alternative').textContent=JSON.stringify({stage:v.stage,action:v.action,text:v.input.text,bytes:v.input.bytes,tokens:v.tokens,visible_pair_counts:v.counts,selected_pair:v.pair,rules_available_now:v.learned,decoded_text:v.decoded},null,2);
    $('source-digest').textContent='core.py SHA-256 '+DATA.source_sha256;
    const region={train:'train_records',encode:'encode',decode:v.action==='text'?'decode':'decode_bytes'}[v.stage],lines=clear('source-lines');
    DATA.snippets[region].forEach(line=>{const button=element('button',String(line.number).padStart(3,' ')+'  '+line.code,'source-line');button.type='button';button.addEventListener('click',()=>{$('line-explanation').textContent=line.explanation;});lines.append(button);});
    $('line-explanation').textContent='Select any Python line to inspect what it does.';
  }
  function hideExplanation(){$('explanation').hidden=true;$('reveal').setAttribute('aria-expanded','false');}
  function reset(){epoch++;invalid=false;loading=false;index=0;$('error').hidden=true;$('error').textContent='';$('prediction').value='';$('import-file').value='';hideExplanation();render();}
  $('step').addEventListener('click',()=>{if(!loading&&!invalid&&index<trace.events.length-1){index++;hideExplanation();render();}});
  $('back').addEventListener('click',()=>{if(!loading&&!invalid&&index>0){index--;hideExplanation();render();}});
  $('reset').addEventListener('click',reset);
  $('preset').addEventListener('change',()=>{trace=DATA.presets[Number($('preset').value)];imported=false;$('import-status').textContent='Built-in traces are regenerated and tested against Python.';reset();});
  $('reveal').addEventListener('click',()=>{const show=$('explanation').hidden;$('explanation').hidden=!show;$('reveal').setAttribute('aria-expanded',String(show));});
  $('import-file').addEventListener('change',async()=>{
    const file=$('import-file').files[0];if(!file)return;const request=++epoch;
    loading=true;invalid=false;$('error').hidden=true;render();
    try{
      if(file.size>Replay.MAX_FILE_BYTES)throw new Error('Trace file exceeds 512,000 bytes.');
      const text=await file.text();if(request!==epoch)return;
      const candidate=Replay.parse(text);trace=candidate;imported=true;
      $('preset').value='custom';
      $('import-status').textContent='Imported: '+trace.label+'. Structural checks passed; BPE was not recomputed. Source digest '+trace.source_sha256;
      reset();
    }catch(error){if(request!==epoch)return;loading=false;invalid=true;$('error').hidden=false;$('error').textContent='Import rejected: '+error.message+' Your last valid replay is preserved and frozen.';render();}
  });
  window.TokenizerLab=Object.freeze({snapshot:()=>Replay.view(trace,index),position:()=>index});
  render();
})();
