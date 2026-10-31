'use strict';
// Native Node browser regression test; Chrome must expose CDP on port 9341.
// 原生 Node 浏览器回归测试；Chrome 需在 9341 端口开放 CDP。
const assert = require('node:assert/strict');
const http = require('node:http');
const fs = require('node:fs');
const path = require('node:path');
const { once } = require('node:events');

const generatorHtml = fs.readFileSync(path.join(__dirname, '../tasks/nuscenes_sam3/web/generator.html'), 'utf8');
const viewerTemplate = fs.readFileSync(path.join(__dirname, '../tasks/nuscenes_sam3/web/scene_viewer.html'), 'utf8');
const cdpOrigin = process.env.CDP_URL || 'http://127.0.0.1:9341';
const posts = [];
const classes = [
  { id: 0, name: 'Unassigned', label: 'Unassigned', color: [255, 255, 255] },
  { id: 1, name: 'class-one', label: 'Class one', color: [220, 70, 60] },
  { id: 2, name: 'class-two', label: 'Class two', color: [50, 145, 210] },
];
const b64 = typed => Buffer.from(typed.buffer, typed.byteOffset, typed.byteLength).toString('base64');
const xyz = (z, x = 0) => b64(new Float32Array([x, 0, z, x + 1, 0, z, x, 1, z]));
const emptyPoints = { xyz: '', labels: '', count: 0 };
const surface = (z1, z2) => ({
  elevation_fill: {
    1: { xyz: xyz(z1, 0), count: 3 },
    2: { xyz: xyz(z2, 2), count: 3 },
  },
});
const runs = entries => b64(new Uint32Array(entries));
const mapData = {
  grid: { width: 3, height: 1, resolution: 1, x_min: 0, y_min: 0, y_max: 1 },
  frames: [
    { elevation_fill: { runs: runs([0, 1, 1,  1, 1, 2]) } },
    { elevation_fill: { runs: runs([1, 1, 1,  2, 1, 2]) } },
  ],
  fused: { elevation_fill: { runs: runs([0, 1, 1,  1, 1, 1,  2, 1, 2]) } },
};
const scene = {
  scene: 'elevation-fill-synthetic',
  classes,
  plane_class_ids: [1, 2],
  bounds: { min: [-1, -1, 0], max: [4, 2, 5] },
  frames: [
    { frame_name: 'frame-0', ego: [0, 0, 0], points: emptyPoints, surfaces: surface(1.25, 2.25) },
    { frame_name: 'frame-1', ego: [1, 0, 0], points: emptyPoints, surfaces: surface(3.25, 4.25) },
  ],
  bev_map: mapData,
};
const square = (x, y, z) => [x, y, z, x + .5, y, z, x + .5, y + .5, z, x, y, z, x + .5, y + .5, z, x, y + .5, z];
const packedMesh = vertices => ({ xyz: b64(new Float32Array(vertices)), count: vertices.length / 3 });
// Shifted occupancy origin with negative XY indices; all source cells stay .5 m.
// 平移占据网格原点，XY 索引为负；所有源单元保持 .5 米。
const alignedObserved = {
  1: square(-2.25, -1.125, 1.25),
  2: square(-1.75, -1.125, 2.25),
};
const alignedInferred = square(-2.25, -.625, 1.75);
const alignedFlat = Object.fromEntries(Object.entries(alignedObserved).map(([id, vertices]) => [id, vertices.map((value, index) => index % 3 === 2 ? 0 : value)]));
const packGroups = groups => Object.fromEntries(Object.entries(groups).map(([id, vertices]) => [id, packedMesh(vertices)]));
const occupancyRecord = zIndices => ({ indices: [[-2, -3, zIndices[0]], [-1, -3, zIndices[1]]], class_ids: [1, 2], point_counts: [3, 3] });
const alignedScene = {
  scene: 'aligned-elevation-original-occupancy-cells', classes, plane_class_ids: [1, 2],
  bounds: { min: [-3, -2, 0], max: [1, 1, 5] },
  frames: [
    { frame_name: 'aligned-0', ego: [-2, -1, 0], points: emptyPoints, surfaces: { occupancy_flat: packGroups(alignedFlat), elevation_fill: packGroups(alignedObserved) } },
    { frame_name: 'aligned-1', ego: [-1.5, -1, 0], points: emptyPoints, surfaces: { occupancy_flat: packGroups(alignedFlat), elevation_fill: packGroups({ 1: square(-2.25, -1.125, 3.25), 2: square(-1.75, -1.125, 4.25) }) } },
  ],
  occupancy_grid: { resolution: .5, origin: [-1.25, .375, 0], frames: [occupancyRecord([2, 4]), occupancyRecord([6, 8])], fused: occupancyRecord([2, 4]) },
  fused_surfaces: {
    occupancy_flat: packGroups(alignedFlat),
    elevation_fill: packGroups({ 1: [...alignedObserved[1], ...alignedInferred], 2: alignedObserved[2] }),
  },
  bev_map: {
    grid: { width: 20, height: 15, resolution: .2, x_min: -3, y_min: -2, y_max: 1 },
    frames: [
      { elevation_fill: { runs: runs([81, 5, 1, 101, 5, 2]) } },
      { elevation_fill: { runs: runs([82, 5, 1, 102, 5, 2]) } },
    ],
    fused: { elevation_fill: { runs: runs([81, 15, 1, 101, 10, 2]), class_heights_scene: { 1: 8, 2: 9 } } },
  },
};
const legacyScene = {
  scene: 'legacy-without-elevation', classes, plane_class_ids: [1, 2],
  bounds: { min: [-1, -1, 0], max: [2, 2, 4] },
  frames: [{ frame_name: 'legacy-frame', points: emptyPoints, surfaces: {} }],
};

const server = http.createServer(async (req, res) => {
  const url = new URL(req.url, 'http://127.0.0.1');
  const json = (value, status = 200) => { res.writeHead(status, { 'Content-Type': 'application/json' }); res.end(JSON.stringify(value)); };
  if (url.pathname === '/') {
    if (url.searchParams.get('page') === 'generator') {
      res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' }); res.end(generatorHtml); return;
    }
    const variant = url.searchParams.get('variant');
    const data = variant === 'legacy' ? legacyScene : variant === 'aligned' ? alignedScene : scene;
    const instrument = `<script>
      window.__testFloatBuffers=[];window.__testDraws=[];
      const __gl=WebGLRenderingContext.prototype,__buffers=new WeakMap(),__locations=new WeakMap();
      let __boundBuffer=null,__color=[];
      const __bindBuffer=__gl.bindBuffer;
      __gl.bindBuffer=function(target,buffer){if(target===this.ARRAY_BUFFER)__boundBuffer=buffer;return __bindBuffer.call(this,target,buffer)};
      const __bufferData=__gl.bufferData;
      __gl.bufferData=function(target,data,usage){if(data instanceof Float32Array){const values=Array.from(data);window.__testFloatBuffers.push(values);if(target===this.ARRAY_BUFFER&&__boundBuffer)__buffers.set(__boundBuffer,values)}return __bufferData.call(this,target,data,usage)};
      const __getUniformLocation=__gl.getUniformLocation;
      __gl.getUniformLocation=function(program,name){const location=__getUniformLocation.call(this,program,name);if(location)__locations.set(location,name);return location};
      const __uniform3fv=__gl.uniform3fv;
      __gl.uniform3fv=function(location,value){if(__locations.get(location)==='u_color')__color=Array.from(value);return __uniform3fv.call(this,location,value)};
      const __drawArrays=__gl.drawArrays;
      __gl.drawArrays=function(mode,first,count){if(mode===this.TRIANGLES)window.__testDraws.push({xyz:(__buffers.get(__boundBuffer)||[]).slice(first*3,(first+count)*3),color:__color.slice(),count});return __drawArrays.call(this,mode,first,count)};
    </script>`;
    const html = viewerTemplate.replace('__SCENE_DATA__', JSON.stringify(data)).replace('<script>\n\'use strict\';', instrument + '<script>\n\'use strict\';');
    res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' }); res.end(html); return;
  }
  if (url.pathname === '/api/config') {
    json({ version: 'v1.0-mini', versions: ['v1.0-mini'], token: 'elevation-test', classes: [{ name: 'road', display_name: 'Road', prompts: 'road', plane: true, color: '#123456' }], scenes: [{ name: 'synthetic-scene', frames: 2, available: true, split: 'mini_train' }], defaults: {}, runs: [] }); return;
  }
  if (url.pathname === '/api/scenes') { json({ version: 'v1.0-mini', scenes: [{ name: 'synthetic-scene', frames: 2, available: true, split: 'mini_train' }] }); return; }
  if (url.pathname === '/api/state') { json({ runs: [] }); return; }
  if (req.method === 'POST') {
    let text = ''; for await (const chunk of req) text += chunk;
    const body = JSON.parse(text); posts.push({ path: url.pathname, body });
    if (url.pathname === '/api/preview') {
      const command = body.compute_elevation_fill ? `generate --compute-elevation-fill --elevation-fill-radius ${body.elevation_fill_radius} --elevation-fill-max-distance ${body.elevation_fill_max_distance}` : 'generate';
      json({ command, selected_scenes: body.scenes, estimated_frames: 2, total_images: 12 }); return;
    }
    if (url.pathname === '/api/classes') { json({ classes_path: 'mock/classes.json' }); return; }
    if (url.pathname === '/api/start') { json({ id: 'unexpected-start', status: 'completed' }); return; }
  }
  json({ error: 'Unknown mock route' }, 404);
});

async function main() {
  server.listen(0, '127.0.0.1'); await once(server, 'listening');
  const origin = 'http://127.0.0.1:' + server.address().port;
  let socket, target, sequence = 0;
  const pending = new Map();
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
    const click = id => evaluate(`document.getElementById(${JSON.stringify(id)}).click()`);
    const change = (id, value) => evaluate(`(()=>{const e=document.getElementById(${JSON.stringify(id)});e.value=${JSON.stringify(value)};e.dispatchEvent(new Event('change',{bubbles:true}));})()`);
    const navigate = async suffix => {
      await send('Page.navigate', { url: origin + suffix });
      await waitFor(`location.href===${JSON.stringify(origin + suffix)} && (location.search.includes('generator') ? window.__generatorUI?.getState().ready : window.__sceneViewerReady===true)`, 'navigate ' + suffix);
    };
    const rendered = async () => {
      await evaluate('new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)))');
      return evaluate('window.__sceneViewer.getState()');
    };

    await send('Page.bringToFront');
    await navigate('/?page=generator');
    assert.equal(await evaluate(`document.getElementById('computeElevationFill').checked`), false, 'generation option defaults off');
    assert.equal(await evaluate(`document.getElementById('elevationFillParams').hidden && document.getElementById('elevationFillRadius').disabled && document.getElementById('elevationFillMaxDistance').disabled`), true, 'parameters hidden and disabled by default');
    await click('computeElevationFill');
    assert.equal(await evaluate(`!document.getElementById('elevationFillParams').hidden && !document.getElementById('elevationFillRadius').disabled && !document.getElementById('elevationFillMaxDistance').disabled`), true, 'enabling exposes editable parameters');
    await change('elevationFillRadius', '3'); await change('elevationFillMaxDistance', '60');
    await evaluate(`document.querySelector('[data-scene="synthetic-scene"]').click()`);
    await click('previewButton'); await waitFor(`!document.getElementById('commandPreview').hidden`, 'mock preview result');
    const preview = posts.filter(post => post.path === '/api/preview');
    assert.equal(preview.length, 1);
    assert.equal(preview[0].body.compute_elevation_fill, true);
    assert.equal(preview[0].body.elevation_fill_radius, 3);
    assert.equal(preview[0].body.elevation_fill_max_distance, 60);
    assert.match(await evaluate(`document.getElementById('commandPreview').textContent`), /--compute-elevation-fill.*--elevation-fill-radius 3.*--elevation-fill-max-distance 60/);
    assert.equal(posts.some(post => post.path === '/api/start'), false, 'preview must not start generation');
    console.log('PASS generator: default-off state, conditional parameter enablement, preview config and flags, no start request');

    await navigate('/?page=viewer&variant=legacy');
    assert.equal(await evaluate(`document.getElementById('elevationFillControl').hidden`), true, 'legacy files hide elevation-fill layer');
    assert.equal(await evaluate(`document.querySelector('#groundMapMethod option[value="elevation_fill"]').disabled`), true, 'legacy files disable elevation-fill map method');
    await navigate('/?page=viewer');
    assert.equal(await evaluate(`document.getElementById('elevationFillControl').hidden`), false, 'surface payload exposes layer');
    assert.equal(await evaluate(`document.getElementById('elevation_fillLayer').checked`), false, 'viewer elevation-fill layer defaults off');
    assert.equal(await evaluate(`document.querySelector('#groundMapMethod option[value="elevation_fill"]').disabled`), false, 'fused elevation map enables method choice');
    assert.equal((await rendered()).triangleCount, 0, 'default-off does not render elevation-fill triangles');

    await click('elevation_fillLayer');
    let state = await rendered();
    assert.deepEqual(state.methods, ['elevation_fill', 'polygon']);
    assert.equal(state.triangleCount, 2, 'current frame renders one triangle per surface class');
    const currentBuffers = await evaluate(`window.__testFloatBuffers.filter(a=>a.length===9)`);
    assert.ok(currentBuffers.some(buffer => buffer.filter((_, index) => index % 3 === 2).every(z => z === 1.25)), 'class 1 triangle preserves measured height');
    assert.ok(currentBuffers.some(buffer => buffer.filter((_, index) => index % 3 === 2).every(z => z === 2.25)), 'class 2 triangle preserves measured height');

    await evaluate(`(()=>{const e=document.getElementById('timeline');e.value='1';e.dispatchEvent(new Event('input',{bubbles:true}));})()`);
    state = await rendered();
    assert.equal(state.frame, 1); assert.equal(state.triangleCount, 2, 'frame switch renders frame 1 surfaces');
    const laterBuffers = await evaluate(`window.__testFloatBuffers.filter(a=>a.length===9)`);
    assert.ok(laterBuffers.some(buffer => buffer.filter((_, index) => index % 3 === 2).every(z => z === 3.25)), 'frame 1 class 1 preserves its distinct height');
    assert.ok(laterBuffers.some(buffer => buffer.filter((_, index) => index % 3 === 2).every(z => z === 4.25)), 'frame 1 class 2 preserves its distinct height');

    await evaluate(`document.querySelector('[data-class="2"]').click()`);
    state = await rendered(); assert.equal(state.triangleCount, 1, 'class filter removes class 2 surface');
    await evaluate(`document.querySelector('[data-class="2"]').click()`);
    await evaluate(`document.querySelector('[data-class="1"]').click()`);
    state = await rendered(); assert.equal(state.triangleCount, 1, 'class filter removes class 1 surface');
    await evaluate(`document.querySelector('[data-class="1"]').click()`);
    await evaluate(`document.getElementById('allFrames').click()`);
    state = await rendered();
    assert.equal(state.allFrames, true); assert.equal(state.triangleCount, 6, 'fused map-backed surfaces draw each of three cells as two triangles');
    const fusedBuffers = await evaluate(`window.__testFloatBuffers`);
    assert.ok(fusedBuffers.some(buffer => buffer.length === 36 && buffer.filter((_, index) => index % 3 === 2).every(z => z === 2.25)), 'fused class 1 height is median of frame heights');
    assert.ok(fusedBuffers.some(buffer => buffer.length === 18 && buffer.filter((_, index) => index % 3 === 2).every(z => z === 3.25)), 'fused class 2 height is median of frame heights');

    await click('bevMapView'); await change('groundMapMethod', 'elevation_fill');
    state = await rendered();
    assert.equal(state.mode, 'bev-map'); assert.equal(state.mapMethod, 'elevation_fill');
    assert.equal(state.mapCells, 3, 'fused map contains three distinct cells, without duplicate frame votes');
    await evaluate(`document.querySelector('[data-class="2"]').click()`);
    state = await rendered(); assert.equal(state.mapCells, 2, 'fused map class filter retains only class 1 cells');
    await evaluate(`document.querySelector('[data-class="2"]').click()`);
    await evaluate(`document.getElementById('allFrames').click()`);
    await evaluate(`(()=>{const e=document.getElementById('timeline');e.value='0';e.dispatchEvent(new Event('input',{bubbles:true}));})()`); state = await rendered();
    assert.equal(state.allFrames, false); assert.equal(state.mapCells, 2, 'frame 0 map changes with selected frame');
    await evaluate(`(()=>{const e=document.getElementById('timeline');e.value='1';e.dispatchEvent(new Event('input',{bubbles:true}));})()`); state = await rendered();
    assert.equal(state.frame, 1); assert.equal(state.mapCells, 2, 'frame 1 map is independently selected');
    await click('scene3dView'); state = await rendered();
    assert.equal(state.mode, '3d', 'switching modes returns to 3D viewer');
    await click('bevMapView'); state = await rendered();
    assert.equal(state.mode, 'bev-map', 'switching modes returns to BEV map');
    console.log('PASS scene viewer: legacy gating, default-off visibility, preserved per-frame heights, class filtering, fused median heights, deduplicated map cells, frame/map/mode transitions');

    await navigate('/?page=viewer&variant=aligned');
    assert.equal(await evaluate(`!document.getElementById('elevationFillNote').hidden && document.getElementById('elevationFillControl').nextElementSibling.id==='elevationFillNote'`), true, 'elevation-fill explanation is visible immediately below its control');
    assert.equal((await rendered()).triangleCount, 0, 'aligned elevation fill also defaults off');
    const resetDraws = () => evaluate('window.__testDraws=[];window.__testFloatBuffers=[]');
    const assertDraws = async (groups, label) => {
      const draws = await evaluate('window.__testDraws');
      const expected = Object.entries(groups).map(([id, vertices]) => ({ xyz: Array.from(new Float32Array(vertices)), color: classes.find(entry => entry.id === Number(id)).color.map(value => value / 255), count: vertices.length / 3 }));
      assert.deepEqual(draws, expected, label + ': exact drawn positions and saved class colors');
      for (const draw of draws) for (let offset = 0; offset < draw.xyz.length; offset += 18) {
        const cell = draw.xyz.slice(offset, offset + 18);
        const xs = cell.filter((_, index) => index % 3 === 0), ys = cell.filter((_, index) => index % 3 === 1);
        assert.equal(Math.max(...xs) - Math.min(...xs), .5, label + ': original .5 m cell X edge');
        assert.equal(Math.max(...ys) - Math.min(...ys), .5, label + ': original .5 m cell Y edge');
      }
      return draws;
    };
    await resetDraws(); await click('occupancy_flatLayer');
    state = await rendered(); assert.equal(state.triangleCount, 4, 'aligned observed occupancy has two original square cells');
    const flatDraws = await assertDraws(alignedFlat, 'original flattened occupancy');
    await click('occupancy_flatLayer'); await rendered();
    await resetDraws(); await click('elevation_fillLayer');
    state = await rendered(); assert.equal(state.triangleCount, 4, 'aligned frame 0 uses two .5 m square meshes');
    const observedDraws = await assertDraws(alignedObserved, 'aligned frame 0 observed cells');
    assert.deepEqual(observedDraws.map(draw => ({ xy: draw.xyz.filter((_, index) => index % 3 !== 2), color: draw.color })), flatDraws.map(draw => ({ xy: draw.xyz.filter((_, index) => index % 3 !== 2), color: draw.color })), 'observed elevation cells retain original occupancy XY positions and class colors exactly');
    await resetDraws();
    await evaluate(`(()=>{const e=document.getElementById('timeline');e.value='1';e.dispatchEvent(new Event('input',{bubbles:true}));})()`);
    state = await rendered(); assert.equal(state.triangleCount, 4, 'aligned frame 1 also retains two .5 m square meshes');
    await assertDraws({ 1: square(-2.25, -1.125, 3.25), 2: square(-1.75, -1.125, 4.25) }, 'aligned frame 1');
    await resetDraws(); await click('allFrames');
    state = await rendered();
    assert.equal(state.allFrames, true);
    assert.equal(state.triangleCount, 6, 'all frames draws the three direct fused .5 m cells once, independent of .2 m map runs');
    const directGroups = { 1: [...alignedObserved[1], ...alignedInferred], 2: alignedObserved[2] };
    const fusedDraws = await assertDraws(directGroups, 'direct aligned fused mesh');
    assert.deepEqual(await evaluate('window.__testFloatBuffers'), Object.values(directGroups).map(vertices => Array.from(new Float32Array(vertices))), 'fused uploads contain only the original packed meshes without .2 m BEV resampling');
    assert.deepEqual(fusedDraws[0].xyz.slice(0, 18), observedDraws[0].xyz, 'fused observed class 1 position and measured height stay exact');
    assert.deepEqual(fusedDraws[1], observedDraws[1], 'fused observed class 2 geometry and color stay exact');
    await resetDraws(); await evaluate(`document.querySelector('[data-class="2"]').click()`);
    state = await rendered(); assert.equal(state.triangleCount, 4, 'fused class filter removes the class 2 original cell');
    await assertDraws({ 1: directGroups[1] }, 'fused class 1 only');
    await evaluate(`document.querySelector('[data-class="2"]').click()`); await rendered();
    await resetDraws(); await evaluate(`document.querySelector('[data-class="1"]').click()`);
    state = await rendered(); assert.equal(state.triangleCount, 2, 'fused class filter removes both class 1 cells');
    await assertDraws({ 2: directGroups[2] }, 'fused class 2 only');
    await evaluate(`document.querySelector('[data-class="1"]').click()`); await rendered();
    await click('bevMapView'); await change('groundMapMethod', 'elevation_fill');
    state = await rendered(); assert.equal(state.mapCells, 25, 'the independent .2 m BEV map still uses its own fused runs');
    assert.match(await evaluate(`document.getElementById('elevationFillNote').textContent`), /original occupancy voxel size/i, 'UI explains that elevation fill retains the original occupancy voxel size');
    console.log('PASS aligned scene viewer: original .5 m negative/shifted lattice, exact observed occupancy positions/colors, per-frame squares, direct fused uploads without .2 m resampling, class filtering, voxel-size UI note');
  } finally {
    if (socket) socket.close();
    if (target) await fetch(cdpOrigin + '/json/close/' + target.id).catch(() => {});
    server.closeAllConnections(); await new Promise(resolve => server.close(resolve));
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
