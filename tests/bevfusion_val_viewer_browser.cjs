'use strict';
// Exercise the offline file:// viewer in real Chromium / 真实浏览器验证离线交互。
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const {pathToFileURL}=require('node:url');
const {once}=require('node:events');

async function main(){
 const pageFile=path.resolve(process.argv[2]);
 const manifest=JSON.parse(fs.readFileSync(path.join(path.dirname(pageFile),'manifest.json'),'utf8'));
 const artifactRoot=path.resolve(process.argv[3]||path.join(path.dirname(pageFile),'browser_check'));
 fs.mkdirSync(artifactRoot,{recursive:true});
 const cdp=process.env.CDP_URL||'http://127.0.0.1:9342';
 const target=await (await fetch(cdp+'/json/new?'+encodeURIComponent('about:blank'),{method:'PUT'})).json();
 const ws=new WebSocket(target.webSocketDebuggerUrl);
 await once(ws,'open');
 let seq=0;const waiting=new Map(),errors=[];
 ws.addEventListener('message',event=>{
   const data=JSON.parse(event.data);
   if(data.method==='Runtime.exceptionThrown')errors.push(data.params.exceptionDetails);
   if(!data.id)return;
   const item=waiting.get(data.id);if(!item)return;waiting.delete(data.id);
   data.error?item.reject(Error(JSON.stringify(data.error))):item.resolve(data.result);
 });
 const send=(method,params={})=>new Promise((resolve,reject)=>{
   const id=++seq;waiting.set(id,{resolve,reject});ws.send(JSON.stringify({id,method,params}));
 });
 const evaluate=async expression=>{
   const result=await send('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true});
   if(result.exceptionDetails)throw Error(JSON.stringify(result.exceptionDetails));
   return result.result.value;
 };
 const waitFor=async(expression,label)=>{
   const start=Date.now();
   while(Date.now()-start<20000){if(await evaluate(expression))return;await new Promise(resolve=>setTimeout(resolve,40));}
   throw Error('Timeout: '+label+' state='+JSON.stringify(await evaluate('window.__BEV_VIEWER__?.getState()')));
 };
 const checks=[];
 try{
  await send('Runtime.enable');await send('Page.enable');
  await send('Emulation.setDeviceMetricsOverride',{width:1600,height:1100,deviceScaleFactor:1,mobile:false});
  await send('Page.navigate',{url:pathToFileURL(pageFile).href});
  await waitFor('window.__BEV_VIEWER__?.getState().ready','initial data');
  const initial=await evaluate('window.__BEV_VIEWER__.getState()');
  assert.equal(initial.scene,'scene-0003');assert.equal(initial.frameIndex,0);
  assert.equal(await evaluate('document.querySelectorAll("#sceneSelect option").length'),8);
  checks.push('Offline file:// initial frame and eight validation scenes load');
  assert.equal(initial.totalFrames,320);
  assert.deepEqual(initial.displayAxes,{up:'+Y',right:'+X',front:'+Y'});
  const orientation=await evaluate('({origin:window.__BEV_VIEWER__.nativeCellToDisplay(100,100),front:window.__BEV_VIEWER__.nativeCellToDisplay(100,120),right:window.__BEV_VIEWER__.nativeCellToDisplay(120,100)})');
  assert.equal(orientation.front.x,orientation.origin.x);assert.ok(orientation.front.y<orientation.origin.y);
  assert.ok(orientation.right.x>orientation.origin.x);assert.equal(orientation.right.y,orientation.origin.y);
  checks.push('Display convention verified: +Y front/up, +X right');
  const initialRecord=manifest.frames.find(frame=>frame.sample_token===initial.sampleToken);
  for(const row of initial.metrics){
    const expected=initialRecord.metrics.per_class[row.name];
    for(const key of ['tp','fp','fn','support'])assert.equal(row[key],expected[key],`${row.name} ${key} exact baseline`);
    assert.equal(row.iou,expected.iou);
  }
  checks.push('Browser float32 decoding and per-class counts match Python inference exactly at threshold 0.5');
  await evaluate('document.getElementById("languageToggle").click()');
  assert.match(await evaluate('document.querySelector("h1").textContent'),/验证集/);
  await evaluate('document.getElementById("languageToggle").click()');
  await evaluate('document.querySelector("#cameraGrid .camera-tile").click()');
  assert.equal(await evaluate('document.getElementById("cameraModal").hidden'),false);
  await evaluate('document.getElementById("closeModal").click()');
  assert.equal(await evaluate('document.getElementById("cameraModal").hidden'),true);
  checks.push('Chinese/English switching and camera enlargement work');
  const pixel=await evaluate('Array.from(document.getElementById("predCanvas").getContext("2d").getImageData(0,0,200,200).data).some((v,i)=>i%4<3&&v>30)');
  assert.equal(pixel,true);checks.push('Prediction canvas contains rendered data');
  await evaluate('window.__BEV_VIEWER__.selectFrame(7)');
  await waitFor('window.__BEV_VIEWER__.getState().ready&&window.__BEV_VIEWER__.getState().frameIndex===7','frame seven');
  const token7=(await evaluate('window.__BEV_VIEWER__.getState()')).sampleToken;
  assert.notEqual(token7,initial.sampleToken);
  await evaluate('window.__BEV_VIEWER__.setClass("road");window.__BEV_VIEWER__.setThreshold(.8);window.__BEV_VIEWER__.setMode("probability")');
  assert.equal((await evaluate('window.__BEV_VIEWER__.getState()')).className,'road');
  assert.equal((await evaluate('window.__BEV_VIEWER__.getState()')).threshold,.8);
  assert.equal((await evaluate('window.__BEV_VIEWER__.getState()')).mode,'probability');
  checks.push('Frame, class, probability mode and threshold controls update state');
  await evaluate('window.__BEV_VIEWER__.selectScene("scene-0018");window.__BEV_VIEWER__.selectScene("scene-0012")');
  await waitFor('window.__BEV_VIEWER__.getState().ready&&window.__BEV_VIEWER__.getState().scene==="scene-0012"','rapid scene switches');
  assert.equal((await evaluate('window.__BEV_VIEWER__.getState()')).frameIndex,0);
  await evaluate('document.getElementById("nextFrame").click()');
  await waitFor('window.__BEV_VIEWER__.getState().ready&&window.__BEV_VIEWER__.getState().frameIndex===1','next button');
  await evaluate('document.getElementById("prevFrame").click()');
  await waitFor('window.__BEV_VIEWER__.getState().ready&&window.__BEV_VIEWER__.getState().frameIndex===0','previous button');
  checks.push('Scene changes, request races and previous/next buttons behave correctly');
  await evaluate('window.__BEV_VIEWER__.setClass("all");window.__BEV_VIEWER__.setMode("mask");window.__BEV_VIEWER__.setThreshold(.5);window.__BEV_VIEWER__.resetView()');
  await evaluate('document.getElementById("showUnknown").click()');
  await evaluate('document.getElementById("showUnknown").click()');
  await evaluate('document.getElementById("playPause").click()');
  await waitFor('window.__BEV_VIEWER__.getState().frameIndex>0','playback advances');
  await evaluate('document.getElementById("playPause").click()');
  assert.equal((await evaluate('window.__BEV_VIEWER__.getState()')).playing,false);
  checks.push('Unknown toggle, view reset and playback controls function');
  await evaluate('window.__BEV_VIEWER__.selectScene("scene-0003");window.__BEV_VIEWER__.selectFrame(0)');
  await waitFor('window.__BEV_VIEWER__.getState().ready&&window.__BEV_VIEWER__.getState().scene==="scene-0003"&&window.__BEV_VIEWER__.getState().frameIndex===0','restore initial');
  const bounds=await evaluate('(()=>{const b=document.getElementById("predCanvas").getBoundingClientRect();return {x:b.x+b.width/2,y:b.y+b.height/2}})()');
  await send('Input.dispatchMouseEvent',{type:'mouseWheel',x:bounds.x,y:bounds.y,deltaX:0,deltaY:-180});
  assert.ok((await evaluate('window.__BEV_VIEWER__.getState()')).zoom>1,'wheel zoom');
  await send('Input.dispatchMouseEvent',{type:'mouseMoved',x:bounds.x,y:bounds.y});
  assert.match(await evaluate('document.getElementById("hoverInfo").textContent'),/\[X,Y\]/);
  await evaluate('window.__BEV_VIEWER__.resetView()');
  assert.equal((await evaluate('window.__BEV_VIEWER__.getState()')).zoom,1);
  for(const scene of manifest.scenes){
    await evaluate(`window.__BEV_VIEWER__.selectScene(${JSON.stringify(scene.name)})`);
    await waitFor(`window.__BEV_VIEWER__.getState().ready&&window.__BEV_VIEWER__.getState().scene===${JSON.stringify(scene.name)}`,'scene '+scene.name);
    await evaluate(`window.__BEV_VIEWER__.selectFrame(${scene.count-1})`);
    await waitFor(`window.__BEV_VIEWER__.getState().ready&&window.__BEV_VIEWER__.getState().frameIndex===${scene.count-1}`,'last frame '+scene.name);
  }
  assert.ok((await evaluate('window.__BEV_VIEWER__.getState()')).cachedFrames<=6,'LRU bounded');
  checks.push('Zoom, hover, all eight scene endpoints and bounded frame cache work');
  await evaluate('window.__BEV_VIEWER__.selectScene("scene-0003")');
  await waitFor('window.__BEV_VIEWER__.getState().ready&&window.__BEV_VIEWER__.getState().scene==="scene-0003"','final first scene');
  await evaluate('window.scrollTo(0,0);new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)))');
  const desktop=await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:false});
  fs.writeFileSync(path.join(artifactRoot,'desktop.png'),Buffer.from(desktop.data,'base64'));
  await send('Emulation.setDeviceMetricsOverride',{width:800,height:1100,deviceScaleFactor:1,mobile:false});
  await evaluate('window.scrollTo(0,0);new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)))');
  const narrow=await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:false});
  fs.writeFileSync(path.join(artifactRoot,'narrow.png'),Buffer.from(narrow.data,'base64'));
  assert.equal(errors.length,0,'No page exceptions');
  checks.push('Desktop/narrow screenshots captured; no page runtime exceptions');
  fs.writeFileSync(path.join(artifactRoot,'browser_check.json'),JSON.stringify({passed:true,url:pathToFileURL(pageFile).href,checks,initial,errors},null,2));
  console.log(JSON.stringify({passed:true,checks,artifacts:artifactRoot},null,2));
 }finally{
  try{await fetch(cdp+'/json/close/'+target.id);}catch{}
  ws.close();
 }
}
main().catch(error=>{console.error(error);process.exitCode=1});
