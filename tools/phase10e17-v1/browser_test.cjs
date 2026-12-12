// Runs in the existing Windows Node runtime; Chrome receives real mouse input via CDP.
const {spawn} = require('node:child_process');
const fs=require('node:fs'), os=require('node:os'), path=require('node:path'), assert=require('node:assert/strict');
const {setTimeout:sleep} = require('node:timers/promises');
const {once}=require('node:events');
const base='http://localhost:'+process.argv[2];
const profile=fs.mkdtempSync(path.join(os.tmpdir(),'furniture-e17-test-'));
const proc=spawn(path.join(process.env.ProgramFiles,'Google','Chrome','Application','chrome.exe'),[
  '--headless=new','--disable-gpu','--disable-background-networking','--disable-component-update','--disable-sync',
  '--no-first-run','--disable-default-apps','--disable-extensions','--no-default-browser-check','--no-proxy-server',
  '--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE localhost','--window-size=1100,950',
  '--remote-debugging-port=0','--user-data-dir='+profile,'about:blank'],{stdio:'ignore'});
const exited=once(proc,'exit');
async function until(fn,label) {
  const end=Date.now()+12000;
  while(Date.now()<end){const value=await fn(); if(value)return value; await sleep(75);}
  throw Error('Timed out waiting for '+label);
}
let ws, n=0; const calls=new Map();
function call(method,params={}) {
  return new Promise((resolve,reject)=>{const id=++n;calls.set(id,{resolve,reject});ws.send(JSON.stringify({id,method,params}));});
}
async function evaluate(expression) {
  const r=await call('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true});
  if(r.exceptionDetails) throw Error(r.exceptionDetails.exception?.description||r.exceptionDetails.text);
  return r.result.value;
}
const q=s=>'document.querySelector('+JSON.stringify(s)+')';
const click=s=>evaluate(q(s)+'.click()');
const status=()=>evaluate(q('#status')+'.textContent');
async function visit(route,selector) {
  await call('Page.navigate',{url:base+route});
  await until(()=>evaluate('location.pathname==='+JSON.stringify(route)+' && !!'+q(selector)),route);
}
async function ready(key) {
  await visit('/review/'+key,'#save');
  try {await until(async()=>await status()==='Ready for review',key+' image decode/hash');}
  catch(err){throw Error(key+': '+await status()+' / '+err.message);}
}
async function drag(a,b) {
  const coords=await evaluate(`(()=>{const svg=document.querySelector('#overlay');svg.scrollIntoView({block:'center'});
    const m=svg.getScreenCTM();return ${JSON.stringify([a,b])}.map(([x,y])=>{const p=new DOMPoint(x,y).matrixTransform(m);return {x:p.x,y:p.y}})})()`);
  await call('Input.dispatchMouseEvent',{type:'mousePressed',button:'left',buttons:1,clickCount:1,...coords[0]});
  await call('Input.dispatchMouseEvent',{type:'mouseMoved',button:'left',buttons:1,...coords[1]});
  await call('Input.dispatchMouseEvent',{type:'mouseReleased',button:'left',buttons:0,clickCount:1,...coords[1]});
}
async function boxes(){return evaluate("[...document.querySelectorAll('#objects article')].map(row=>[...row.querySelectorAll('[type=number]')].map(i=>+i.value))");}
const closeBox=(actual,expected)=>{assert.equal(actual.length,4);actual.forEach((v,i)=>assert.ok(Math.abs(v-expected[i])<1,[v,expected[i]].toString()));};
async function set(selector,v,event='input'){
  await evaluate(`(()=>{const e=${q(selector)};e.value=${JSON.stringify(v)};e.dispatchEvent(new Event('${event}',{bubbles:true}));})()`);
}
async function test() {
  const f=path.join(profile,'DevToolsActivePort');
  const port=await until(()=>fs.existsSync(f)&&fs.readFileSync(f,'utf8').split('\n')[0],'Chrome launch');
  const pages=await (await fetch('http://127.0.0.1:'+port+'/json/list')).json();
  ws=new WebSocket(pages.find(p=>p.type==='page').webSocketDebuggerUrl);
  await new Promise((ok,fail)=>{ws.onopen=ok;ws.onerror=fail});
  ws.onmessage=e=>{const m=JSON.parse(e.data),p=calls.get(m.id);if(p){calls.delete(m.id);m.error?p.reject(Error(m.error.message)):p.resolve(m.result)}};
  await visit('/','a[href="/creator"]');
  await until(()=>evaluate("document.images.length===2 && [...document.images].every(i=>i.complete && i.naturalWidth>0)"),'gallery thumbnails');
  for(const [key,width,hash,credit] of [
    ['195256255',6016,'7db18d8b012eaa8e5f2b9ec3c794ae477e6256aa9a93a441f7ac6240838c31e4','Shixart1985 · CC BY 2.0'],
    ['178637758',4608,'afac29a2a9fd5c2789617a8da267d1f47377768369c46ad2f3a9a8921b494179','Alexhalipchuk · CC BY 4.0']]){
    await ready(key);assert.equal(await evaluate('photo.naturalWidth'),width);
    const visible=await evaluate('document.body.innerText');
    assert.ok(visible.includes(credit)&&visible.includes(hash)&&visible.includes('commons.wikimedia.org'));
    assert.deepEqual(await boxes(),[]);assert.equal(await evaluate("document.querySelectorAll('[name^=complete_] option:checked[value=unknown]').length"),7);
  }
  console.log('PASS gallery and two real review seeds: original pixels, source, credit, licence, hash, seven unknown, no boxes');
  await visit('/creator','#file');
  assert.equal(await evaluate('document.querySelector("form").checkValidity()'),false);
  await evaluate(`(async()=>{const r=await fetch('/photo/fixture');const b=await r.blob();const dt=new DataTransfer();
    dt.items.add(new File([b],'fixture.png',{type:'image/png'}));const f=document.querySelector('#file');
    document.querySelector('[name=creator_id]').value='previous synthetic contributor';f.files=dt.files;f.dispatchEvent(new Event('change'));})()`);
  await until(()=>evaluate("document.querySelector('#identity').textContent.includes('SHA-256')"),'creator intake hash');
  assert.equal(await evaluate("document.querySelector('[name=creator_id]').value"),'');
  await click('#exportIntake');assert.match(await status(),/permission fields/);
  const receipt=await evaluate(`(async()=>{
    const sel=document.querySelector('fieldset label select');sel.value='E1';sel.dispatchEvent(new Event('change'));
    for(const k of ['photo_id','creator_id','source_group_id','room_id','capture_group_id','source','credit','permission_evidence'])
      form.elements.namedItem(k).value='SYNTHETIC-'+k;
    form.elements.namedItem('exposure').value='not_model_exposed_attested';
    form.elements.namedItem('permission_date').value='2026-01-01';
    for(const e of form.querySelectorAll('input[type=checkbox]'))e.checked=true;
    const input=document.querySelector('#permissionFile'),dt=new DataTransfer();
    dt.items.add(new File(['Synthetic evidence fixture only'],'test.txt'));input.files=dt.files;
    await input.onchange({target:input});
    const old=HTMLAnchorElement.prototype.click;
    let body;const create=URL.createObjectURL;
    URL.createObjectURL=function(blob){body=blob;return create.call(URL,blob)};
    HTMLAnchorElement.prototype.click=function(){};
    try{document.querySelector('#exportIntake').click();}finally{URL.createObjectURL=create;HTMLAnchorElement.prototype.click=old;}
    return JSON.parse(await body.text());
  })()`);
  assert.equal(receipt.slot,'E1');assert.equal(receipt.purpose,'independent_evaluation');
  assert.equal(receipt.annotations_active,false);assert.equal(receipt.training_authorized,false);
  assert.ok(Object.values(receipt.class_completeness).every(x=>x.status==='unknown'));
  assert.deepEqual(receipt.annotations,[]);
  console.log('PASS synthetic creator evaluation-slot receipt exported in memory before annotation, fixed purpose and seven unknown classes');
  console.log('PASS creator file intake: local decode/hash, previous contributor cleared, missing grant blocked');
  await ready('fixture');
  assert.deepEqual(await boxes(),[[200,100,300,180]]);
  await evaluate("document.querySelector('#stage').style.width='600px'");
  assert.equal(await evaluate('photo.getBoundingClientRect().width'),600);
  await click('#draw');await drag([20,20],[100,70]);closeBox((await boxes())[1],[20,20,100,70]);
  await drag([40,40],[55,55]);closeBox((await boxes())[1],[35,35,115,85]);
  await drag([113,83],[128,98]);closeBox((await boxes())[1],[35,35,130,100]);
  const row='#objects article:nth-child(2) ';
  for (const c of ['sofa','chair','table','bed','desk','cabinet','lamp']) {
    await set(row+'select',c,'change');assert.equal(await evaluate(q(row+'select')+'.value'),c);
  }
  await click(row+'button:nth-of-type(2)');assert.match(await status(),/reviewer, date/);
  await set('[name=reviewer]','SYNTHETIC TEST');await set('[name=reviewed_at]','2026-01-01');
  await set(row+'input[type=text]','Synthetic ambiguous fixture');
  await click(row+'button:nth-of-type(2)');assert.match(await evaluate(q(row+'strong')+'.textContent'),/ignored/);
  await set('[name=complete_lamp]','complete','change');await click('#save');
  await until(async()=>(await status()).includes('category evidence'),'missing evidence rejected');
  await set('[name=evidence_lamp]','Synthetic test coverage');
  await click('#save');await until(async()=>(await status()).includes('mark partial'),'unresolved completeness rejected');
  await set('[name=complete_lamp]','partial','change');await click('#save');
  await until(()=>evaluate(q('#revision')+".textContent==='Revision 1'"),'private revision 1');
  await ready('fixture');closeBox((await boxes())[1],[35,35,130,100]);
  assert.match(await evaluate(q(row+'strong')+'.textContent'),/ignored/);
  assert.equal(await evaluate(q('[name=complete_lamp]')+'.value'),'partial');
  const native='#objects article:first-child ';
  await set(native+'input[type=number]','199','change');await click('#undo');
  assert.equal((await boxes())[0][0],200);
  await set(native+'input[type=number]','195','change');await click('#save');
  await until(()=>evaluate(q('#revision')+".textContent==='Revision 2'"),'corrected revision');
  const checks=await evaluate(`(async()=>{const p=await(await fetch('/project/fixture')).json();
    const post=(url,doc)=>fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(doc)}).then(r=>r.status);
    return [p.draft.active,p.draft.identity.source_annotations.annotations[0].box,p.draft.annotations[0].box,
      p.draft.annotations[0].native_annotation,p.draft.completeness.lamp.status,
      await post('/draft/fixture',{...p.draft,active:true}),await post('/activate',p.draft),
      await post('/draft/fixture',{...p.draft,identity:{...p.identity,source_id:'wrong'}})]})()`);
  assert.deepEqual(checks,[false,[200,100,300,180],[195,100,300,180],{instance:'test-only',box:[200,100,300,180]},'unknown',400,404,400]);
  console.log('PASS synthetic real mouse draw/move/resize at 1.5x, seven labels, ignore, evidence gates, correction/undo, revision reload, native identity and activation rejection');
}
(async()=>{try {await test();} finally {
  if(ws?.readyState===1){ws.send(JSON.stringify({id:++n,method:'Browser.close'}));ws.close();}
  const done=await Promise.race([exited.then(()=>true),sleep(3500).then(()=>false)]);
  if(!done){proc.kill();await exited;}
  fs.rmSync(profile,{recursive:true,force:true,maxRetries:5,retryDelay:250});
}})().catch(e=>{console.error(e);process.exitCode=1;});
