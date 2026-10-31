'use strict';
// Native Node browser regression test; Chrome must expose CDP on port 9341.
// 原生 Node 浏览器回归测试；Chrome 需在 9341 端口开放 CDP。
const assert = require('node:assert/strict');
const http = require('node:http');
const fs = require('node:fs');
const path = require('node:path');
const { once } = require('node:events');

const html = fs.readFileSync(path.join(__dirname, '../tasks/nuscenes_sam3/web/generator.html'), 'utf8');
const mini = 'v1.0-mini', trainval = 'v1.0-trainval';
const outputRoot = 'project/output/bev_dataset';
const scenes = version => [
  { name: 'scene-one', description: version, frames: 20, available: true, split: version === mini ? 'mini_train' : 'trainval' },
  { name: 'scene-two', description: 'Second scene', frames: 10, available: true, split: version === mini ? 'mini_val' : 'trainval' },
  { name: 'missing-scene', frames: 10, available: false, reason: 'Missing local media' },
];
const savedScenes = () => [
  { name: 'scene-one', frames: 20, dataset_frames: 20, complete_scene: true, available: true, reason: '' },
  { name: 'scene-two', frames: 4, dataset_frames: 10, complete_scene: false, available: true, reason: 'Only 4 saved frames / 仅保存了4帧' },
  { name: 'missing-scene', frames: 0, dataset_frames: 10, complete_scene: false, available: false, reason: 'Missing saved semantic frames / 缺少已保存语义帧' },
];
const source = (id, extra = {}) => ({ id, status: 'completed', version: mini, scenes: ['scene-one', 'scene-two'], progress: { current: 2, total: 2 }, output_dir: 'saved/' + id, log_tail: 'Saved source frames', result_url: '/results/' + id + '/index.html', ...extra });
let mode = 'normal', runs = [], stateRequests = 0, heldExport = null, sceneBehavior = null;
const posts = [], exportBehaviors = [], exportSceneBehaviors = [], exportSceneRequests = [];
const heldResponses = new Set();
function resetRuns() {
  runs = [source('legacy-source', { version: undefined }), source('generation-source', { kind: 'generation', version: trainval, config: { version: mini } }), source('other-version', { kind: 'generation', version: mini, config: { version: trainval } }), source('failed-source', { status: 'failed' }), source('old-dataset', { kind: 'bev_dataset', source_run_id: 'legacy-source', output_dir: outputRoot + '/old-dataset', result_url: null })];
  if (mode === 'active' || mode === 'transition') runs.push(source('active-job', { kind: 'generation', status: 'running' }));
}
const server = http.createServer(async (req, res) => {
  const url = new URL(req.url, 'http://localhost');
  const json = (value, status = 200) => { res.writeHead(status, { 'Content-Type': 'application/json' }); res.end(JSON.stringify(value)); };
  if (url.pathname === '/') { res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' }); res.end(html); return; }
  if (url.pathname === '/api/config') {
    resetRuns();
    json({ version: mini, versions: [mini, trainval], token: 'dataset-test', ...(mode === 'fallback' ? {} : { bev_dataset_root: outputRoot }), classes: [{ name: 'road', display_name: 'Road', prompts: 'road', plane: true, color: '#123456' }], scenes: scenes(mini), defaults: {}, runs }); return;
  }
  if (url.pathname === '/api/scenes') {
    const version = url.searchParams.get('version'), behavior = sceneBehavior; sceneBehavior = null;
    const send = () => { heldResponses.delete(send); behavior?.error ? json({ error: 'Mock scene load failure' }, 503) : json({ version, scenes: scenes(version) }); };
    if (behavior?.hold) { behavior.release = send; heldResponses.add(send); } else send();
    return;
  }
  if (url.pathname === '/api/state') {
    stateRequests++;
    runs = runs.map(run => run.id === 'new-dataset' ? { ...run, status: 'completed', progress: { current: 2, total: 2 }, log_tail: 'Exported 2 saved frames' } : run);
    json({ runs }); return;
  }
  const exportMatch = url.pathname.match(/^\/api\/runs\/([^/]+)\/bev-scenes$/);
  if (exportMatch) {
    const id = decodeURIComponent(exportMatch[1]), behavior = exportSceneBehaviors.shift() || {};
    exportSceneRequests.push(id);
    const send = () => {
      heldResponses.delete(send);
      if (behavior.error) { json({ error: 'Mock export scene load failure' }, 503); return; }
      json({ source_run_id: behavior.mismatch ? 'wrong-source' : id, version: id === 'other-version' ? trainval : mini, scenes: savedScenes(), output_root: outputRoot, ...behavior.response });
    };
    if (behavior.hold) { behavior.release = send; heldResponses.add(send); } else send();
    return;
  }
  if (req.method === 'POST') {
    let text = ''; for await (const chunk of req) text += chunk;
    const body = JSON.parse(text); posts.push({ path: url.pathname, body, token: req.headers['x-generator-token'] });
    if (url.pathname === '/api/classes') { json({ classes_path: 'test/classes.json' }); return; }
    if (url.pathname === '/api/export-bev-dataset') {
      const behavior = exportBehaviors.shift() || {};
      const send = () => {
        heldExport = null;
        if (behavior.error) { json({ error: 'Mock export failure: source frames unavailable' }, 409); return; }
        const run = source('new-dataset', { kind: 'bev_dataset', source_run_id: body.source_run_id, version: body.version, scenes: body.scenes, status: 'queued', progress: { current: 0, total: 2 }, output_dir: outputRoot + '/new-dataset', result_url: null, log_tail: 'Export queued' });
        runs.unshift(run); json(run);
      };
      if (behavior.hold) heldExport = send; else send();
      return;
    }
    json({ error: 'Unexpected inference endpoint' }, 500); return;
  }
  if (url.pathname.startsWith('/api/runs/')) {
    const id = decodeURIComponent(url.pathname.slice('/api/runs/'.length));
    const run = runs.find(item => item.id === id); json(run || { error: 'Unknown run' }, run ? 200 : 404); return;
  }
  json({ error: 'Unknown route' }, 404);
});

async function main() {
  server.listen(0, '127.0.0.1'); await once(server, 'listening');
  const origin = 'http://127.0.0.1:' + server.address().port;
  const cdpOrigin = process.env.CDP_URL || 'http://127.0.0.1:9341';
  let socket, target, sequence = 0; const pending = new Map();
  try {
    const response = await fetch(cdpOrigin + '/json/new?' + encodeURIComponent('about:blank'), { method: 'PUT' });
    assert.ok(response.ok, 'Chrome CDP endpoint must accept new targets'); target = await response.json();
    socket = new WebSocket(target.webSocketDebuggerUrl); await once(socket, 'open');
    socket.addEventListener('message', event => {
      const message = JSON.parse(event.data); if (!message.id) return;
      const waiter = pending.get(message.id); if (!waiter) return; pending.delete(message.id);
      message.error ? waiter.reject(Error(message.error.message)) : waiter.resolve(message.result);
    });
    const send = (method, params = {}) => new Promise((resolve, reject) => { const id = ++sequence; pending.set(id, { resolve, reject }); socket.send(JSON.stringify({ id, method, params })); });
    const evaluate = async expression => {
      const result = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
      if (result.exceptionDetails) throw Error(JSON.stringify(result.exceptionDetails)); return result.result.value;
    };
    const waitFor = async (expression, label, timeout = 10000) => {
      const deadline = Date.now() + timeout;
      while (Date.now() < deadline) { if (await evaluate(expression)) return; await new Promise(resolve => setTimeout(resolve, 25)); }
      throw Error('Timed out: ' + label);
    };
    const waitLocal = async (predicate, label) => {
      const deadline = Date.now() + 10000;
      while (Date.now() < deadline) { if (predicate()) return; await new Promise(resolve => setTimeout(resolve, 10)); }
      throw Error('Timed out: ' + label);
    };
    const click = id => evaluate(`document.getElementById(${JSON.stringify(id)}).click()`);
    const change = (id, value) => evaluate(`(() => {const el=document.getElementById(${JSON.stringify(id)});el.value=${JSON.stringify(value)};el.dispatchEvent(new Event('change',{bubbles:true}));})()`);
    const selectRun = async id => {
      await evaluate(`document.querySelector('[data-run-id="${id}"]').click()`);
      await waitFor(`document.getElementById('jobId').textContent===${JSON.stringify(id)}`, 'select run ' + id);
    };
    const choose = (name = 'scene-one') => evaluate(`document.querySelector('[data-scene="${name}"]').click()`);
    const chooseExport = (name = 'scene-one') => evaluate(`document.querySelector('[data-export-scene="${name}"]').click()`);
    const disabled = () => evaluate(`document.getElementById('exportBevDataset').disabled`);
    const exportSelection = () => evaluate(`window.__generatorUI.getState().exportSelected`);
    const loaded = version => waitFor(`document.getElementById('datasetVersion').value===${JSON.stringify(version)}&&document.getElementById('sceneList').getAttribute('aria-busy')==='false'&&document.querySelector('[data-scene="scene-one"]')`, 'loaded ' + version);
    const exportLoaded = id => waitFor(`window.__generatorUI.getState().exportSourceId===${JSON.stringify(id)}&&!window.__generatorUI.getState().exportLoading&&document.querySelectorAll('[data-export-scene]').length===3`, 'export scenes ' + id);
    const sourceReady = async id => { await selectRun(id); await exportLoaded(id); };
    const navigate = async suffix => {
      await send('Page.navigate', { url: origin + '/?' + suffix });
      await waitFor(`location.search===${JSON.stringify('?' + suffix)}&&window.__generatorUI?.getState().ready`, 'bootstrap ' + suffix); await loaded(mini);
    };
    await send('Page.bringToFront');
    await navigate('normal'); await exportLoaded('legacy-source');
    assert.equal(await evaluate(`document.getElementById('temporalRelabel').checked`), false);
    assert.equal(await evaluate(`document.getElementById('temporalRelabelParams').hidden&&document.getElementById('temporalPixelRadius').disabled`), true);
    await click('temporalRelabel');
    assert.equal(await evaluate(`document.getElementById('temporalRelabelParams').hidden||document.getElementById('temporalPixelRadius').disabled`), false);
    assert.deepEqual(await evaluate(`window.__generatorUI.getConfig().temporal_relabel`), {enabled:true,max_time_gap:.75,depth_tolerance:.75,depth_relative:.02,pixel_radius:2,min_votes:1});
    await click('temporalRelabel');
    assert.equal(await evaluate(`window.__generatorUI.getConfig().temporal_relabel.enabled`), false);
    assert.equal(await disabled(), true, 'export starts with no scene selected');
    assert.deepEqual(await exportSelection(), []);
    assert.match(await evaluate(`document.getElementById('bevDatasetEligibility').textContent`), /export checklist/);
    assert.match(await evaluate(`document.getElementById('exportBevDataset').title`), /export checklist/);
    assert.equal(await evaluate(`!!(document.getElementById('bevExportSceneSection').compareDocumentPosition(document.getElementById('exportBevDataset'))&Node.DOCUMENT_POSITION_FOLLOWING)`), true, 'checklist precedes action buttons');
    assert.match(await evaluate(`document.getElementById('bevDatasetSource').textContent`), /legacy-source.*completed.*Source version.*v1.0-mini.*project\/output\/bev_dataset/);
    assert.equal(await evaluate(`document.querySelector('[data-export-scene="missing-scene"]').disabled`), true);
    const list = await evaluate(`document.getElementById('bevExportSceneList').textContent`);
    for (const phrase of [/20 \/ 20/, /Complete scene/, /4 \/ 10/, /Partial scene/, /Missing saved semantic frames/]) assert.match(list, phrase);
    const note = await evaluate(`Array.from(document.querySelectorAll('.notice')).find(el=>el.textContent.startsWith('Export uses')).textContent`);
    for (const phrase of [/currently selected completed/, /Only saved frames/, /does not run fresh inference/, /surface classes only/, /symbolic links/, /full-frame fused surface occupancy flattened to Z=0/, /点云\/六路图片=当前帧/, /仅导出已保存帧/]) assert.match(note, phrase);
    await click('selectAllExportScenes');
    assert.deepEqual(await exportSelection(), ['scene-one', 'scene-two'], 'select all excludes missing scenes');
    assert.match(await evaluate(`document.getElementById('bevExportSceneSummary').textContent`), /2 scenes.*24 saved frames/);
    assert.equal(await evaluate(`window.__generatorUI.getState().selectedScenes.length`), 0);
    assert.equal(await disabled(), false, 'export works without upper inference selection');
    await choose(); await click('clearScenes'); assert.equal(await disabled(), false, 'upper selection does not affect export');
    const initialRequests = exportSceneRequests.length;
    await selectRun('legacy-source'); await change('samples', '2');
    assert.equal(exportSceneRequests.length, initialRequests, 'same selected completed source does not reload on updates');
    await selectRun('old-dataset'); assert.equal(await disabled(), true, 'dataset jobs cannot be sources');
    assert.deepEqual(await exportSelection(), []);
    assert.equal(await evaluate(`document.querySelectorAll('[data-export-scene]').length`), 0);
    assert.match(await evaluate(`document.getElementById('outputDir').textContent`), /Dataset output.*project\/output\/bev_dataset\/old-dataset/);
    assert.equal(await evaluate(`document.getElementById('resultLink').hidden`), true);
    await selectRun('failed-source'); assert.equal(await disabled(), true, 'failed generation cannot be a source');
    await sourceReady('other-version');
    assert.deepEqual(await exportSelection(), [], 'source switch resets selections');
    await chooseExport(); assert.equal(await disabled(), false, 'source version can differ from upper dataset version');
    assert.equal(await evaluate(`document.getElementById('datasetVersion').value`), mini);
    assert.match(await evaluate(`document.getElementById('bevDatasetSource').textContent`), /Source version.*v1.0-trainval/);
    await sourceReady('generation-source'); assert.deepEqual(await exportSelection(), []); await chooseExport();
    assert.equal(await disabled(), false, 'explicit generation kind accepted');
    await change('bevResolution', '0'); assert.equal(await disabled(), true);
    await change('bevResolution', '0.3'); assert.equal(await disabled(), true, 'ROI must have an integral cell count');
    await change('bevResolution', '100000000'); await change('bevRoiSize', '100000000'); assert.equal(await disabled(), true, 'parameters stay below backend numeric bound');
    await change('bevResolution', '0.5'); await change('bevRoiSize', '0.000000000001'); assert.equal(await disabled(), true, 'grid needs at least one cell');
    await change('bevRoiSize', '10000'); assert.equal(await disabled(), true, 'excessive BEV grid rejected');
    await change('bevRoiSize', '80'); await choose('scene-two');
    // Historical export is independent of editable classes, inference scenes and inference parameters.
    // 历史导出独立于类别草稿、生成场景选择和推理参数。
    await evaluate(`document.querySelector('[data-field="name"]').value='';document.querySelector('[data-field="prompts"]').value='';document.querySelector('[data-field="display_name"]').value='My edited class';document.querySelector('[data-field="plane"]').checked=false;document.querySelector('[data-field="name"]').dispatchEvent(new Event('input',{bubbles:true}));`);
    await change('samples', '7'); await change('startIndex', '3'); await change('maxEdge', '0');
    assert.equal(await evaluate(`document.getElementById('generateButton').disabled`), true);
    assert.equal(await disabled(), false, 'invalid generation config does not block saved-label export');
    exportBehaviors.push({ hold: true, error: true });
    await click('exportBevDataset'); await waitLocal(() => heldExport, 'export request received');
    assert.equal(await disabled(), true);
    assert.equal(await evaluate(`document.getElementById('previewButton').disabled&&document.getElementById('generateButton').disabled`), true);
    heldExport();
    await waitFor(`document.getElementById('validationMessage').textContent.includes('Mock export failure')`, 'export failure displayed');
    await waitFor(`!document.getElementById('exportBevDataset').disabled`, 'retry enabled');
    await change('bevRoiSize', '80'); await selectRun('generation-source');
    assert.match(await evaluate(`document.getElementById('validationMessage').textContent`), /Mock export failure/, 'export error persists across update and history rendering');
    assert.deepEqual(await exportSelection(), ['scene-one'], 'failed POST keeps source checklist selection');
    await sourceReady('other-version'); await click('selectAllExportScenes');
    await click('exportBevDataset');
    await waitFor(`document.getElementById('jobId').textContent==='new-dataset'`, 'export job selected');
    assert.equal(await disabled(), true, 'export result cannot become generation source');
    assert.deepEqual(await exportSelection(), []);
    assert.equal(await evaluate(`document.querySelectorAll('[data-export-scene]').length`), 0, 'export result clears checklist');
    assert.match(await evaluate(`document.getElementById('progressText').textContent`), /0 \/ 2 frames/);
    assert.match(await evaluate(`document.getElementById('logPanel').textContent`), /Export queued/);
    await waitFor(`document.getElementById('statusText').textContent.includes('Export completed')`, 'export polling completed');
    assert.ok(stateRequests > 0);
    assert.match(await evaluate(`document.getElementById('progressText').textContent`), /2 \/ 2 frames/);
    assert.match(await evaluate(`document.getElementById('logPanel').textContent`), /Exported 2 saved frames/);
    assert.match(await evaluate(`document.getElementById('outputDir').textContent`), /Dataset output.*new-dataset/);
    assert.equal(await evaluate(`document.getElementById('resultLink').hidden`), true);
    const history = await evaluate(`document.getElementById('runHistory').textContent`);
    assert.match(history, /legacy-source · Generation/); assert.match(history, /new-dataset · BEV dataset export/); assert.match(history, /Source \/ 来源：other-version/);
    await sourceReady('other-version'); assert.equal(await disabled(), true, 'history source reload starts unselected');
    assert.deepEqual(await evaluate(`({display:document.querySelector('[data-field="display_name"]').value,name:document.querySelector('[data-field="name"]').value,plane:document.querySelector('[data-field="plane"]').checked,version:document.getElementById('datasetVersion').value,scenes:window.__generatorUI.getConfig().scenes,samples:document.getElementById('samples').value,start:document.getElementById('startIndex').value,resolution:document.getElementById('bevResolution').value,roi:document.getElementById('bevRoiSize').value,maxEdge:document.getElementById('maxEdge').value})`), { display: 'My edited class', name: '', plane: false, version: mini, scenes: ['scene-two'], samples: '7', start: '3', resolution: '0.5', roi: '80', maxEdge: '0' });
    const exports = posts.filter(post => post.path === '/api/export-bev-dataset');
    assert.equal(exports.length, 2);
    assert.deepEqual(exports[0].body, { source_run_id: 'generation-source', version: mini, scenes: ['scene-one'], bev_resolution: 0.5, bev_roi_size: 80 });
    assert.deepEqual(exports[1].body, { source_run_id: 'other-version', version: trainval, scenes: ['scene-one', 'scene-two'], bev_resolution: 0.5, bev_roi_size: 80 });
    assert.equal(exports[1].token, 'dataset-test');
    assert.equal(posts.some(post => ['/api/start', '/api/preview'].includes(post.path)), false, 'export never invokes inference endpoints');
    await chooseExport(); await click('clearExportScenes'); assert.equal(await disabled(), true, 'empty export checklist disables export'); await chooseExport();
    const heldScenes = { hold: true }; sceneBehavior = heldScenes;
    await change('datasetVersion', trainval);
    await waitFor(`document.getElementById('sceneList').getAttribute('aria-busy')==='true'`, 'upper scene load begins');
    assert.equal(await disabled(), false, 'upper scene loading does not block source export');
    await waitLocal(() => heldScenes.release, 'upper scene request held'); heldScenes.release(); await loaded(trainval);
    sceneBehavior = { error: true }; await change('datasetVersion', mini);
    await waitFor(`!document.getElementById('retryScenes').hidden`, 'upper scene error');
    assert.equal(await disabled(), false, 'upper scene error does not block source export');
    await click('retryScenes'); await loaded(mini); assert.equal(await disabled(), false, 'upper scene retry does not clear export selection');
    const stale = { hold: true, response: { version: 'stale-version', scenes: [{ name: 'stale-scene', frames: 99, available: true }] } }; exportSceneBehaviors.push(stale);
    await click('refreshExportScenes'); await waitLocal(() => stale.release, 'held source refresh');
    assert.equal(await disabled(), true); assert.deepEqual(await exportSelection(), [], 'refresh starts unselected');
    await sourceReady('legacy-source'); await chooseExport('scene-two'); stale.release();
    // A round-trip on the same browser lets the older fetch callback settle.
    // 浏览器完成一次往返后核对迟到响应没有覆盖当前来源。
    await evaluate(`new Promise(resolve=>setTimeout(resolve,50))`);
    assert.deepEqual(await exportSelection(), ['scene-two']);
    assert.equal(await evaluate(`window.__generatorUI.getState().exportVersion`), mini);
    assert.equal(await evaluate(`!!document.querySelector('[data-export-scene="stale-scene"]')`), false);
    exportSceneBehaviors.push({ error: true }); await click('refreshExportScenes');
    await waitFor(`!document.getElementById('retryExportScenes').hidden`, 'source load error');
    assert.equal(await disabled(), true); assert.match(await evaluate(`document.getElementById('bevExportSceneStatus').textContent`), /Mock export scene load failure/);
    const failedRequests = exportSceneRequests.length;
    await selectRun('legacy-source'); await change('samples', '8');
    assert.equal(exportSceneRequests.length, failedRequests, 'failed load waits for explicit retry');
    await click('retryExportScenes'); await exportLoaded('legacy-source'); assert.deepEqual(await exportSelection(), []);
    exportSceneBehaviors.push({ mismatch: true }); await click('refreshExportScenes');
    await waitFor(`document.getElementById('bevExportSceneStatus').textContent.includes('Source response mismatch')`, 'mismatched response rejected');
    assert.equal(await evaluate(`document.querySelectorAll('[data-export-scene]').length`), 0); assert.equal(await disabled(), true);
    await click('retryExportScenes'); await exportLoaded('legacy-source');
    mode = 'active'; await navigate('active'); await sourceReady('legacy-source'); await chooseExport();
    assert.equal(await disabled(), true, 'another active job blocks export');
    await selectRun('active-job'); assert.equal(await disabled(), true, 'active source ineligible');
    assert.equal(await evaluate(`document.querySelectorAll('[data-export-scene]').length`), 0);
    const beforeTransition = exportSceneRequests.filter(id => id === 'active-job').length;
    runs = runs.map(run => run.id === 'active-job' ? { ...run, status: 'completed' } : run);
    runs.push(source('polling-job', { status: 'running' }));
    await exportLoaded('active-job');
    assert.equal(exportSceneRequests.filter(id => id === 'active-job').length, beforeTransition + 1, 'selected source becoming completed loads once');
    await chooseExport();
    const beforePoll = exportSceneRequests.length;
    await selectRun('active-job');
    await waitFor(`window.__generatorUI.getState().runs.some(run=>run.id==='polling-job')`, 'poll discovers active job');
    const beforeRepeat = stateRequests;
    await waitLocal(() => stateRequests > beforeRepeat, 'additional polling cycle');
    assert.equal(exportSceneRequests.length, beforePoll, 'polling completed source does not reload checklist');
    assert.deepEqual(await exportSelection(), ['scene-one'], 'polling preserves explicit selection');
    mode = 'fallback'; await navigate('fallback');
    // The endpoint root also falls back when omitted, independently of boot metadata.
    // 端点及启动信息未指定输出根目录时使用默认路径。
    exportSceneBehaviors.push({ response: { output_root: null } }); await sourceReady('generation-source');
    assert.match(await evaluate(`document.getElementById('bevDatasetSource').textContent`), /Output root \/ 输出根目录：output\/bev_dataset/);
    if (process.env.GENERATOR_URL) {
      await send('Page.navigate', { url: process.env.GENERATOR_URL });
      await waitFor(`window.__generatorUI?.getState().ready`, 'live bootstrap', 60000);
      const capability = await evaluate(`fetch('/api/config').then(r=>r.json()).then(data=>data.capabilities?.bev_dataset_export)`);
      assert.equal(capability, true);
      const liveSource = process.env.GENERATOR_SOURCE_ID || '20261023_113257_099735_6a66';
      await selectRun(liveSource);
      await waitFor(`window.__generatorUI.getState().exportSourceId===${JSON.stringify(liveSource)}&&!window.__generatorUI.getState().exportLoading&&document.querySelector('[data-export-scene]:not(:disabled)')`, 'live completed source scenes', 60000);
      assert.deepEqual(await exportSelection(), []);
      assert.equal(await evaluate(`document.getElementById('datasetVersion').value`), mini, 'live upper version stays mini');
      assert.deepEqual(await evaluate(`window.__generatorUI.getState().selectedScenes`), [], 'live upper scene selection stays empty');
      const liveScene = process.env.GENERATOR_SCENE;
      if (liveScene) await chooseExport(liveScene); else await evaluate(`document.querySelector('[data-export-scene]:not(:disabled)').click()`);
      assert.equal(await disabled(), false, 'live saved source export ready without upper selection');
      if (process.env.GENERATOR_SCENE_COUNT) {
        assert.equal(await evaluate(`document.querySelectorAll('[data-export-scene]:not(:disabled)').length`), Number(process.env.GENERATOR_SCENE_COUNT));
      }
      if (process.env.GENERATOR_TOTAL_FRAMES) {
        assert.equal(await evaluate(`window.__generatorUI.getState().exportScenes.filter(scene=>scene.available).reduce((sum,scene)=>sum+scene.frames,0)`), Number(process.env.GENERATOR_TOTAL_FRAMES));
      }
      if (process.env.GENERATOR_SECOND_SOURCE_ID) {
        const secondSource = process.env.GENERATOR_SECOND_SOURCE_ID;
        await selectRun(secondSource);
        await waitFor(`window.__generatorUI.getState().exportSourceId===${JSON.stringify(secondSource)}&&!window.__generatorUI.getState().exportLoading&&document.querySelector('[data-export-scene]:not(:disabled)')`, 'live second source scenes', 60000);
        assert.deepEqual(await exportSelection(), [], 'live source switch clears export selection');
        assert.equal(await disabled(), true, 'live second source requires explicit export selection');
        if (process.env.GENERATOR_SECOND_SCENE) {
          assert.deepEqual(await evaluate(`Array.from(document.querySelectorAll('[data-export-scene]:not(:disabled)'),box=>box.dataset.exportScene)`), [process.env.GENERATOR_SECOND_SCENE]);
        }
        assert.equal(await evaluate(`document.getElementById('datasetVersion').value`), mini);
        assert.deepEqual(await evaluate(`window.__generatorUI.getState().selectedScenes`), []);
      }
      console.log('PASS actual generator: independent saved-source checklist, source counts/frames and source switch reset; no export POST');
    }
    console.log('PASS BEV dataset export: source checklist, complete/partial/missing, explicit selections, version/payload independence, config preservation, stale/error/mismatch guards, status transition and polling');
  } finally {
    heldExport?.(); for (const release of heldResponses) release();
    if (socket) socket.close();
    if (target) await fetch(cdpOrigin + '/json/close/' + target.id).catch(() => {});
    server.closeAllConnections(); await new Promise(resolve => server.close(resolve));
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
