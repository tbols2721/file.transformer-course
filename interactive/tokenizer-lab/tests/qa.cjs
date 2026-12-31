/* Existing Playwright/Chrome only. Outputs stay outside the repository. */
const {chromium}=require(process.env.PLAYWRIGHT_MODULE||'playwright');
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const {pathToFileURL}=require('node:url');
const Replay=require('../source/model.js');
const {execFileSync}=require('node:child_process');
const presets=JSON.parse(fs.readFileSync(path.join(__dirname,'../fixtures/presets.json'),'utf8'));
const fileURL=pathToFileURL(path.resolve(__dirname,'../tokenizer-lab.html')).href;
const output=process.env.QA_OUTPUT||'/tmp/tokenizer-lab-qa';fs.mkdirSync(output,{recursive:true});
const longTrace=execFileSync(process.env.PYTHON||'python3',[path.resolve(__dirname,'../../../code/tokenizer_build/trace.py'),
 '--training','é'.repeat(64),'--heldout','</script><img src=x onerror=alert(1)>é🐙','--merges','4'],{encoding:'utf8'});
(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_PATH||'/usr/bin/google-chrome'}),report=[];
 for(const viewport of [{width:1440,height:1000},{width:390,height:844},{width:720,height:500}]){
  const context=await browser.newContext({viewport,offline:true,reducedMotion:'reduce'}),page=await context.newPage(),errors=[],requests=[];
  page.on('pageerror',error=>errors.push(error.message));page.on('console',msg=>{if(['warning','error'].includes(msg.type()))errors.push(msg.text());});
  page.on('request',request=>requests.push(request.url()));
  await context.route('**/*',route=>route.request().url()===fileURL?route.continue():route.abort());
  await page.goto(fileURL);
  assert.equal(await page.title(),'Tokenizer Workshop · From text to reversible IDs');
  assert.equal(page.url(),fileURL);assert.match(await page.locator('h1').innerText(),/boundaries change/);
  const fit=async()=>assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),'page overflow');
  await fit();await page.screenshot({path:output+`/initial-${viewport.width}.png`,fullPage:true});
  let snapshots=0;
  for(let p=0;p<presets.length;p++){
   await page.locator('#preset').selectOption(String(p));assert.equal(await page.locator('#prediction').inputValue(),'');
   const trace=presets[p];
   for(let i=0;i<trace.events.length;i++){
    const actual=await page.evaluate(()=>TokenizerLab.snapshot());assert.deepEqual(actual,Replay.view(trace,i));
    assert.equal(await page.locator('#vocab-count').textContent(),`(${actual.learned.length})`);
    assert.equal(await page.locator('#rules tr').count(),actual.learned.length);
    const tokenLabels=await page.locator('#tokens .tile strong').allTextContents();assert.deepEqual(tokenLabels,actual.ids.map(id=>'ID '+id));
    assert.equal(await page.locator('#decode-panel').isVisible(),actual.stage==='decode');
    assert.equal(await page.locator('#decision').isVisible(),['count','select'].includes(actual.action));
    if(actual.decoded!==null)assert.equal(await page.locator('#decode-value').textContent(),JSON.stringify(trace.heldout.text));
    await fit();snapshots++;
    if(i===3){await page.locator('#back').click();assert.deepEqual(await page.evaluate(()=>TokenizerLab.snapshot()),Replay.view(trace,i-1));await page.locator('#step').click();assert.deepEqual(await page.evaluate(()=>TokenizerLab.snapshot()),actual);}
    if(i<trace.events.length-1)await page.locator('#step').click();else assert.equal(await page.locator('#step').isDisabled(),true);
   }
  }
  await page.locator('#preset').selectOption('1');
  await page.locator('#prediction').fill('Three observations, two replacements. <script>throw 1</script>');
  await page.locator('#reveal').click();assert.equal(await page.locator('#explanation').isVisible(),true);
  await page.locator('#step').focus();await page.keyboard.press('Enter');assert.equal(await page.evaluate(()=>TokenizerLab.position()),1);
  assert.equal(await page.locator('#explanation').isVisible(),false);
  await page.locator('#step').click();await page.screenshot({path:output+`/overlap-selected-${viewport.width}.png`,fullPage:true});
  await page.locator('#step').click();assert.deepEqual((await page.evaluate(()=>TokenizerLab.snapshot())).ids,[256,256]);
  await page.screenshot({path:output+`/overlap-replaced-${viewport.width}.png`,fullPage:true});
  await page.locator('#reset').click();assert.equal(await page.locator('#prediction').inputValue(),'');assert.equal(await page.evaluate(()=>TokenizerLab.position()),0);
  await page.locator('details.import summary').click();
  const upload=async(name,data)=>page.locator('#import-file').setInputFiles({name,mimeType:'application/json',buffer:Buffer.from(data)});
  await page.locator('#step').click();const valid=await page.evaluate(()=>TokenizerLab.snapshot());
  await upload('bad.json','{bad');await page.waitForFunction(()=>!document.getElementById('error').hidden);
  assert.deepEqual(await page.evaluate(()=>TokenizerLab.snapshot()),valid);assert.equal(await page.locator('#step').isDisabled(),true);assert.match(await page.locator('#state-badge').textContent(),/LAST VALID/);
  await upload('bad-again.json',JSON.stringify({schema:'wrong'}));assert.deepEqual(await page.evaluate(()=>TokenizerLab.snapshot()),valid);
  await page.locator('#reset').click();assert.equal(await page.locator('#error').isVisible(),false);assert.equal(await page.evaluate(()=>TokenizerLab.position()),0);
  const escaped=structuredClone(presets[0]);escaped.label='<img src=x onerror=alert(1)>';
  await upload('custom.json',JSON.stringify(escaped));await page.waitForFunction(()=>document.getElementById('state-badge').textContent==='IMPORTED REPLAY');
  assert.equal(await page.locator('img').count(),0);assert.match(await page.locator('#import-status').textContent(),/<img src=x/);
  await upload('oversized.json',' '.repeat(512001));await page.waitForFunction(()=>!document.getElementById('error').hidden);assert.match(await page.locator('#error').textContent(),/512,000/);
  await page.locator('#preset').selectOption('4');assert.equal(await page.locator('#error').isVisible(),false);
  await upload('unicode-and-literal-markup.json',longTrace);await page.waitForFunction(()=>document.getElementById('state-badge').textContent==='IMPORTED REPLAY');
  await fit();assert.equal((await page.evaluate(()=>TokenizerLab.snapshot())).input.bytes.length,128);
  while((await page.evaluate(()=>TokenizerLab.snapshot())).stage==='train')await page.locator('#step').click();
  assert.match(await page.locator('#input-text').textContent(),/<img src=x/);assert.equal(await page.locator('img').count(),0);await fit();
  // Simulate a delayed local file read, then change configuration before it resolves.
  await page.evaluate(()=>{const original=File.prototype.text;window.restoreFileText=()=>File.prototype.text=original;File.prototype.text=function(){return new Promise(resolve=>setTimeout(()=>original.call(this).then(resolve),150));};});
  await upload('delayed.json',JSON.stringify(presets[0]));assert.equal(await page.locator('#step').isDisabled(),true);assert.match(await page.locator('#state-badge').textContent(),/IMPORT PENDING/);await page.locator('#preset').selectOption('7');await page.waitForTimeout(220);
  assert.deepEqual(await page.evaluate(()=>TokenizerLab.snapshot()),Replay.view(presets[7],0));await page.evaluate(()=>restoreFileText());
  for(let i=0;i<3;i++){await page.locator('#step').click();await page.locator('#back').click();await page.locator('#reset').click();}
  const sourceDetails=page.locator('details').filter({has:page.locator('#source-lines')});await sourceDetails.locator('summary').click();
  await page.locator('.source-line').first().click();assert.match(await page.locator('#line-explanation').textContent(),/Define/);
  await fit();assert.deepEqual(errors,[]);assert.deepEqual(requests,[fileURL]);
  report.push({viewport,snapshots,source:'actual offline file:// opening',externalRequests:0,errors,
   checks:['every Python snapshot and rendered ID/rule count','no future vocabulary','step/back restoration','repeated reset and end bounds','keyboard Enter','prediction/reveal reset','invalid/oversized/repeated imports','128-byte Unicode input and literal markup safety','stale async import cancellation','source explanations','no page overflow','reduced motion']});
  await context.close();
 }
 const zoomContext=await browser.newContext({viewport:{width:1440,height:1000},offline:true}),zoomPage=await zoomContext.newPage();
 await zoomPage.goto(fileURL);await zoomPage.locator('#preset').selectOption('4');await zoomPage.evaluate(()=>document.documentElement.style.zoom='2');
 await zoomPage.locator('#workbench').scrollIntoViewIfNeeded();await zoomPage.locator('#step').click();
 assert.ok(await zoomPage.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
 await zoomPage.screenshot({path:output+'/zoom-200.png',fullPage:true});
 report.push({viewport:{width:1440,height:1000},cssZoom:'200%',checks:['rendered layout','no horizontal page overflow','step interaction']});
 await zoomContext.close();
 await browser.close();fs.writeFileSync(output+'/browser-qa.json',JSON.stringify(report,null,2)+'\n');console.log(JSON.stringify(report,null,2));
})().catch(error=>{console.error(error);process.exit(1);});
