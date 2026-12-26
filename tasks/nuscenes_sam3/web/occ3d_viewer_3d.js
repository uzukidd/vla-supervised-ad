const OCC3D_UNKNOWN = 18;
const OCC3D_BLANK = 19;

function occ3dVoxelClass(volume, index, mask) {
  const label = volume.semantics[index];
  const camera = volume.mask_camera[index] !== 0;
  const lidar = volume.mask_lidar[index] !== 0;
  const observed = (mask !== 'lidar' && camera) || (mask !== 'camera' && lidar);
  if (observed && label <= 17) return label === 17 ? label : (volume.source_semantics?.[index] || label);
  // Legacy previews only identify occupied cells observed by at least one sensor.
  const occupied = volume.occupied_mask ? volume.occupied_mask[index] !== 0 : (camera || lidar) && label < 17;
  return occupied ? OCC3D_UNKNOWN : OCC3D_BLANK;
}

function occ3dOccupiedSemantic(volume, index) {
  const id = volume.occupied_semantics?.[index] ?? volume.semantics[index];
  if (!volume.occupied_semantics && !volume.mask_camera[index] && !volume.mask_lidar[index]) return null;
  return id < 17 ? (volume.source_semantics?.[index] || id) : null;
}

function drawMotionMarkers(ctx, markers, width, height) {
  const labels = [];
  ctx.font = '600 12px Consolas, monospace';
  ctx.textBaseline = 'middle';
  ctx.lineJoin = ctx.lineCap = 'round';
  for (const {x, y, tip, text, observed} of markers) {
    const color = observed ? '#71ffdc' : '#ffc66e';
    const w = Math.ceil(ctx.measureText(text).width) + 14;
    const left = Math.max(2, Math.min(width - w - 2, x - w / 2));
    // Prefer the side opposite the arrow. Stagger labels for nearby tracks.
    const side = tip && tip.y < y ? 1 : -1;
    let cy;
    for (let i = 0; i < height / 12; i++) {
      const candidate = y + side * (i % 2 ? -1 : 1) * (32 + 24 * Math.floor(i / 2));
      if (candidate < 12 || candidate > height - 12) continue;
      if (labels.some(l => left < l.left + l.w + 4 && left + w + 4 > l.left && Math.abs(l.cy - candidate) < 24)) continue;
      cy = candidate;
      break;
    }
    if (cy == null) continue;
    labels.push({left, cy, w, color, text});
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(left + w / 2, cy);
    ctx.strokeStyle = color;
    ctx.lineWidth = 1;
    ctx.stroke();
  }
  for (const {x, y, tip, observed} of markers) {
    const color = observed ? '#71ffdc' : '#ffc66e';
    ctx.beginPath();
    ctx.arc(x, y, 3, 0, 2 * Math.PI);
    ctx.fillStyle = color;
    ctx.fill();
    if (!tip) continue;
    const dx = tip.x - x, dy = tip.y - y, length = Math.hypot(dx, dy);
    if (length < 1e-4) continue; // Pointing directly along the line of sight.
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(Math.atan2(dy, dx));
    const end = Math.max(20, length);
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.lineTo(end, 0);
    ctx.moveTo(end - 7, -4);
    ctx.lineTo(end, 0);
    ctx.lineTo(end - 7, 4);
    ctx.lineWidth = 5;
    ctx.strokeStyle = '#09131e';
    ctx.stroke();
    ctx.lineWidth = 2.5;
    ctx.strokeStyle = color;
    ctx.stroke();
    ctx.restore();
  }
  for (const {left, cy, w, color, text} of labels) {
    ctx.fillStyle = 'rgba(7, 19, 31, .93)';
    ctx.fillRect(left, cy - 10, w, 20);
    ctx.fillStyle = color;
    ctx.fillRect(left, cy - 10, 3, 20);
    ctx.fillText(text, left + 8, cy + 1);
  }
}

function createOcc3DView(canvas, shape, lower, resolution, colors, motionLayer, lidarColors = null) {
  const [nx, ny, nz] = shape;
  const voxelCount = nx * ny * nz;
  const free = 17;
  const unknown = OCC3D_UNKNOWN;
  let unknownOpacity = .12;
  const unknownFallbackColor = [112, 134, 158];
  const stride = 16; // Three float32 coordinates followed by four normalized color bytes.
  const zeroCounts = { shown: 0, total: 0 };
  if (![nx, ny, nz].every(size => Number.isSafeInteger(size) && size > 0)
      || !Number.isSafeInteger(voxelCount) || !lower.every(Number.isFinite)
      || !Number.isFinite(resolution) || resolution <= 0) return null;

  let gl, webgl2;
  try {
    const options = { alpha: false, depth: true, antialias: false };
    gl = canvas.getContext('webgl2', options);
    webgl2 = !!gl;
    if (!gl) gl = canvas.getContext('webgl', options);
  } catch {
    return null;
  }
  if (!gl) return null;

  // Grid-centered coordinates in voxel units keep the camera numerically stable.
  // World centers are lower + (index + 0.5) * resolution on each axis.
  const half = shape.map(n => n / 2);
  const radius = Math.hypot(...half);
  const tanHalfFov = Math.tan(Math.PI / 8);
  const camera = { target: [0, 0, 0], yaw: -Math.PI / 3, pitch: Math.PI / 4, zoom: 1 };
  const matrix = new Float32Array(16);
  const objectLineStreams = [
    { color: [1, 1, 0, 1], vertices: new Float32Array(0) },
    { color: [0, 1, 1, 1], vertices: new Float32Array(0) },
  ];
  let packed = null;
  let selection = null;
  let resources;
  let pendingDraw = false;

  function shader(type, source) {
    const part = gl.createShader(type);
    gl.shaderSource(part, source);
    gl.compileShader(part);
    if (!gl.getShaderParameter(part, gl.COMPILE_STATUS)) {
      const message = gl.getShaderInfoLog(part);
      gl.deleteShader(part);
      throw new Error(message);
    }
    return part;
  }

  function createResources() {
    const instancing = webgl2 ? gl : gl.getExtension('ANGLE_instanced_arrays');
    if (!instancing) throw new Error('WebGL instancing is unavailable.');
    const divisor = webgl2 ? gl.vertexAttribDivisor.bind(gl) : instancing.vertexAttribDivisorANGLE.bind(instancing);
    const drawCubes = webgl2 ? gl.drawElementsInstanced.bind(gl) : instancing.drawElementsInstancedANGLE.bind(instancing);
    const version = webgl2 ? '#version 300 es\n' : '';
    const attribute = webgl2 ? 'in' : 'attribute';
    const vertex = shader(gl.VERTEX_SHADER, `${version}
      ${attribute} vec4 a_vertex;
      ${attribute} vec3 a_center;
      ${attribute} vec4 a_color;
      uniform mat4 u_matrix;
      uniform float u_opacity;
      uniform float u_pointSize;
      ${webgl2 ? 'out' : 'varying'} mediump vec4 v_color;
      void main() {
        gl_Position = u_matrix * vec4(a_center + a_vertex.xyz, 1.0);
        gl_PointSize = u_pointSize;
        v_color = vec4(a_color.rgb * a_vertex.w, a_color.a * u_opacity);
      }`);
    const fragment = shader(gl.FRAGMENT_SHADER, `${version}
      precision mediump float;
      ${webgl2 ? 'in mediump vec4 v_color; out vec4 pixel;' : 'varying mediump vec4 v_color;'}
      void main() { ${webgl2 ? 'pixel' : 'gl_FragColor'} = v_color; }`);
    const program = gl.createProgram();
    gl.attachShader(program, vertex);
    gl.attachShader(program, fragment);
    gl.linkProgram(program);
    gl.deleteShader(vertex);
    gl.deleteShader(fragment);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      const message = gl.getProgramInfoLog(program);
      gl.deleteProgram(program);
      throw new Error(message);
    }

    const corners = [
      [-.5, -.5, -.5], [.5, -.5, -.5], [.5, .5, -.5], [-.5, .5, -.5],
      [-.5, -.5, .5], [.5, -.5, .5], [.5, .5, .5], [-.5, .5, .5],
    ];
    const faces = [
      [0, 3, 2, 1, .58], [4, 5, 6, 7, 1], [0, 1, 5, 4, .85],
      [1, 2, 6, 5, .72], [2, 3, 7, 6, .75], [3, 0, 4, 7, .82],
    ];
    const vertices = [];
    const indices = [];
    for (const [a, b, c, d, shade] of faces) {
      const first = vertices.length / 4;
      for (const i of [a, b, c, d]) vertices.push(...corners[i], shade);
      for (const i of [0, 1, 2, 0, 2, 3]) indices.push(first + i);
    }
    const cubeVertices = gl.createBuffer();
    const cubeIndices = gl.createBuffer();
    const cubes = gl.createBuffer();
    const unknownCubes = gl.createBuffer();
    const lidarBuffer = gl.createBuffer();
    const lineBuffers = objectLineStreams.map(() => gl.createBuffer());
    if (!cubeVertices || !cubeIndices || !cubes || !unknownCubes || !lidarBuffer || lineBuffers.some(buffer => !buffer)) {
      throw new Error('Could not allocate WebGL buffers.');
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, cubeVertices);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(vertices), gl.STATIC_DRAW);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, cubeIndices);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint8Array(indices), gl.STATIC_DRAW);

    gl.clearColor(12 / 255, 19 / 255, 28 / 255, 1);
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.CULL_FACE);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    return {
      program, cubeVertices, cubeIndices, cubes, unknownCubes, lidarBuffer, lineBuffers, divisor, drawCubes,
      vertex: gl.getAttribLocation(program, 'a_vertex'),
      center: gl.getAttribLocation(program, 'a_center'),
      color: gl.getAttribLocation(program, 'a_color'),
      matrix: gl.getUniformLocation(program, 'u_matrix'),
      opacity: gl.getUniformLocation(program, 'u_opacity'),
      pointSize: gl.getUniformLocation(program, 'u_pointSize'),
    };
  }

  try {
    resources = createResources();
  } catch {
    return null;
  }

  function makeStream(count) {
    const buffer = new ArrayBuffer(count * stride);
    const xyz = new Float32Array(buffer);
    const rgba = new Uint8Array(buffer);
    return {
      count, buffer,
      write(slot, index, label, alpha = 255, color = colors[label]) {
        // XYZ C order: Z varies fastest, then Y, then X.
        const xy = Math.floor(index / nz);
        const base = slot * 4;
        xyz[base] = Math.floor(xy / ny) + .5 - half[0];
        xyz[base + 1] = xy % ny + .5 - half[1];
        xyz[base + 2] = index % nz + .5 - half[2];
        rgba.set(color, slot * stride + 12);
        rgba[slot * stride + 15] = alpha;
      },
    };
  }

  function buildGeometry(volume, mask, showUnknown, enabledClasses, percent, roads) {
    function isEnabled(label, index) {
      if (roads?.has(index)) return true;
      if (label === unknown) {
        const semantic = occ3dOccupiedSemantic(volume, index);
        return showUnknown && (semantic === null || enabledClasses.has(semantic));
      }
      return enabledClasses.has(label);
    }
    const totals = [0, 0];
    const enabledTotals = [0, 0];
    for (let i = 0; i < voxelCount; i++) {
      const label = occ3dVoxelClass(volume, i, mask);
      if (label === OCC3D_BLANK || label === free) continue;
      const group = label === unknown && !roads?.has(i) ? 1 : 0;
      totals[group]++;
      if (isEnabled(label, i)) enabledTotals[group]++;
    }
    const counts = totals.map(total => Math.round(total * percent / 100));
    const streams = counts.map((count, group) => makeStream(Math.min(count, enabledTotals[group])));
    const [cubes, unknownCubes] = streams;

    // Sample from the full streams so visibility toggles leave sample positions fixed.
    function chooseOrdinal(group, slot) {
      if (totals[group] === counts[group]) return slot;
      const start = Math.floor(slot * totals[group] / counts[group]);
      const end = Math.floor((slot + 1) * totals[group] / counts[group]);
      const hash = Math.imul(slot + 1, 0x45d9f3b);
      return start + (((hash ^ (hash >>> 16)) >>> 0) % (end - start));
    }
    const visited = [0, 0];
    const sampled = [0, 0];
    const written = [0, 0];
    const next = counts.map((count, group) => count ? chooseOrdinal(group, 0) : -1);
    for (let i = 0; i < voxelCount; i++) {
      const label = occ3dVoxelClass(volume, i, mask);
      if (label === OCC3D_BLANK || label === free) continue;
      const group = label === unknown && !roads?.has(i) ? 1 : 0;
      if (visited[group]++ !== next[group]) continue;
      sampled[group]++;
      next[group] = sampled[group] < counts[group] ? chooseOrdinal(group, sampled[group]) : -1;
      if (!isEnabled(label, i)) continue;
      const slot = written[group]++;
      if (group === 0) cubes.write(slot, i, label, 255, roads?.get(i)?.rgb);
      else {
        const semantic = occ3dOccupiedSemantic(volume, i);
        const color = semantic === null ? unknownFallbackColor : colors[semantic];
        unknownCubes.write(slot, i, label, 255, color);
      }
    }
    streams.forEach((stream, group) => { stream.count = written[group]; });
    return {
      cubes, unknownCubes,
      shown: written[0] + written[1],
      total: enabledTotals[0] + enabledTotals[1],
    };
  }

  function upload() {
    if (!resources || !packed) return;
    for (const kind of ['cubes', 'unknownCubes']) {
      if (!packed[kind].count) continue;
      gl.bindBuffer(gl.ARRAY_BUFFER, resources[kind]);
      gl.bufferData(gl.ARRAY_BUFFER, new Uint8Array(packed[kind].buffer, 0, packed[kind].count * stride), gl.DYNAMIC_DRAW);
    }
  }

  function uploadObjectLines() {
    if (!resources || gl.isContextLost()) return;
    objectLineStreams.forEach(({ vertices }, index) => {
      if (!vertices.length) return;
      gl.bindBuffer(gl.ARRAY_BUFFER, resources.lineBuffers[index]);
      gl.bufferData(gl.ARRAY_BUFFER, vertices, gl.DYNAMIC_DRAW);
    });
  }

  let motionMarkers = [];
  // Each six-float record is one segment in current ego coordinates, in meters.
  function setObjectLines(boxLines, trackLines, markers = []) {
    motionMarkers = markers;
    if (motionLayer) motionLayer.hidden = !markers.length;
    [boxLines, trackLines].forEach((lines, index) => {
      const vertices = new Float32Array(lines.length - lines.length % 6);
      for (let i = 0; i < vertices.length; i += 3) {
        // Invert world = lower + (gridCentered + half) * resolution.
        for (let axis = 0; axis < 3; axis++) {
          vertices[i + axis] = (lines[i + axis] - lower[axis]) / resolution - half[axis];
        }
      }
      objectLineStreams[index].vertices = vertices;
    });
    uploadObjectLines();
    draw();
  }

  function update(volume, mask, showUnknown, enabledClasses, percent = 100, roads = null) {
    if (!volume || ![volume.semantics, volume.mask_lidar, volume.mask_camera]
      .every(field => field && field.length === voxelCount)) {
      selection = packed = null;
      draw();
      return { ...zeroCounts };
    }
    const classKey = [...enabledClasses].join(',');
    if (!selection || selection.volume !== volume || selection.mask !== mask
        || selection.showUnknown !== showUnknown || selection.percent !== percent
        || selection.classKey !== classKey || selection.roads !== roads) {
      packed = buildGeometry(volume, mask, showUnknown, enabledClasses, percent, roads);
      selection = { volume, mask, showUnknown, classKey, percent, roads };
      upload();
    }
    draw();
    return { shown: packed.shown, total: packed.total };
  }

  function setUnknownOpacity(value) {
    unknownOpacity = Math.min(1, Math.max(0, value));
    draw();
  }

  function basis() {
    const sinYaw = Math.sin(camera.yaw), cosYaw = Math.cos(camera.yaw);
    const sinPitch = Math.sin(camera.pitch), cosPitch = Math.cos(camera.pitch);
    return {
      right: [-sinYaw, cosYaw, 0],
      up: [-cosYaw * sinPitch, -sinYaw * sinPitch, cosPitch],
      back: [cosYaw * cosPitch, sinYaw * cosPitch, sinPitch],
    };
  }

  function distanceAt(aspect) {
    const fit = radius * 1.06 / Math.sin(Math.atan(tanHalfFov * Math.min(aspect, 1)));
    return fit * camera.zoom;
  }

  function project(aspect) {
    const { right, up, back } = basis();
    const distance = distanceAt(aspect);
    const near = Math.max(distance * .001, .01);
    const far = distance + radius * 4 + Math.hypot(...camera.target);
    const depth = (far + near) / (near - far);
    const xScale = 1 / (tanHalfFov * aspect);
    const yScale = 1 / tanHalfFov;
    const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    const eyeDepth = distance + dot(back, camera.target);
    for (let i = 0; i < 3; i++) {
      matrix[i * 4] = right[i] * xScale;
      matrix[i * 4 + 1] = up[i] * yScale;
      matrix[i * 4 + 2] = back[i] * depth;
      matrix[i * 4 + 3] = -back[i];
    }
    matrix[12] = -dot(right, camera.target) * xScale;
    matrix[13] = -dot(up, camera.target) * yScale;
    matrix[14] = -eyeDepth * depth + (2 * far * near) / (near - far);
    matrix[15] = eyeDepth;
    return matrix;
  }

  function renderMotion(width, height) {
    if (!motionLayer || !motionMarkers.length) return;
    if (motionLayer.width !== canvas.width) motionLayer.width = canvas.width;
    if (motionLayer.height !== canvas.height) motionLayer.height = canvas.height;
    const ctx = motionLayer.getContext('2d');
    ctx.setTransform(canvas.width / width, 0, 0, canvas.height / height, 0, 0);
    ctx.clearRect(0, 0, width, height);
    // Same grid origin, view and perspective divide as the WebGL box vertices.
    function screen(point) {
      const [x, y, z] = point.map((v, i) => (v - lower[i]) / resolution - half[i]);
      const clip = i => matrix[i] * x + matrix[i + 4] * y + matrix[i + 8] * z + matrix[i + 12];
      const w = clip(3);
      if (w <= 0 || Math.abs(clip(2)) > w) return null;
      return {x: (1 + clip(0) / w) * width / 2, y: (1 - clip(1) / w) * height / 2};
    }
    const visible = [];
    for (const {center, tip, text, observed} of motionMarkers) {
      const p = screen(center);
      if (p && p.x >= 0 && p.x <= width && p.y >= 0 && p.y <= height) {
        visible.push({...p, tip: tip && screen(tip), text, observed});
      }
    }
    drawMotionMarkers(ctx, visible, width, height);
  }

  function bindStream(buffer, step) {
    const { center, color, divisor } = resources;
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.enableVertexAttribArray(center);
    gl.vertexAttribPointer(center, 3, gl.FLOAT, false, stride, 0);
    divisor(center, step);
    gl.enableVertexAttribArray(color);
    gl.vertexAttribPointer(color, 4, gl.UNSIGNED_BYTE, true, stride, 12);
    divisor(color, step);
  }

  function renderObjectLines() {
    const { vertex, center, color, divisor, lineBuffers } = resources;
    gl.disable(gl.DEPTH_TEST);
    gl.disableVertexAttribArray(vertex);
    gl.vertexAttrib4f(vertex, 0, 0, 0, 1);
    gl.disableVertexAttribArray(color);
    gl.enableVertexAttribArray(center);
    divisor(center, 0);
    objectLineStreams.forEach(({ vertices, color: lineColor }, index) => {
      if (!vertices.length) return;
      gl.bindBuffer(gl.ARRAY_BUFFER, lineBuffers[index]);
      gl.vertexAttribPointer(center, 3, gl.FLOAT, false, 0, 0);
      gl.vertexAttrib4f(color, ...lineColor);
      gl.drawArrays(gl.LINES, 0, vertices.length / 3);
    });
    gl.enable(gl.DEPTH_TEST);
  }

  let lidarSource = null;
  let lidarClasses = null;
  let lidarPoints = null;
  let lidarVisible = false;

  function uploadLidar() {
    if (!resources || gl.isContextLost() || !lidarPoints?.byteLength) return;
    gl.bindBuffer(gl.ARRAY_BUFFER, resources.lidarBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, lidarPoints, gl.STATIC_DRAW);
  }

  function setLidarPoints(points, visible, classes = null) {
    lidarVisible = visible;
    if (points !== lidarSource || classes !== lidarClasses) {
      lidarSource = points;
      lidarClasses = classes;
      lidarPoints = points ? new ArrayBuffer(points.length / 3 * stride) : null;
      if (lidarPoints) {
        const xyz = new Float32Array(lidarPoints);
        const rgba = new Uint8Array(lidarPoints);
        for (let i = 0, j = 0; i < points.length; i += 3, j++) {
          for (let axis = 0; axis < 3; axis++) {
            xyz[j * 4 + axis] = (points[i + axis] - lower[axis]) / resolution - half[axis];
          }
          const id = classes?.[j];
          const rgb = classes ? (lidarColors ? (lidarColors[id] ?? colors[0]) : colors[id < free ? id : 0]) : [89, 242, 255];
          rgba.set(rgb, j * stride + 12);
          rgba[j * stride + 15] = 255;
        }
        uploadLidar();
      }
    }
    draw();
  }

  function renderLidar(scale) {
    const { vertex, lidarBuffer, pointSize } = resources;
    // Draw over the voxel faces so points inside occupied cubes stay visible.
    gl.disable(gl.DEPTH_TEST);
    gl.disableVertexAttribArray(vertex);
    gl.vertexAttrib4f(vertex, 0, 0, 0, 1);
    bindStream(lidarBuffer, 0);
    gl.uniform1f(pointSize, Math.max(1, 1.6 * scale));
    gl.drawArrays(gl.POINTS, 0, lidarPoints.byteLength / stride);
    gl.enable(gl.DEPTH_TEST);
  }

  function render() {
    pendingDraw = false;
    const cssWidth = canvas.clientWidth;
    const cssHeight = canvas.clientHeight;
    if (!resources || gl.isContextLost() || !cssWidth || !cssHeight) return;
    const scale = Math.min(window.devicePixelRatio || 1, 2, 2048 / Math.max(cssWidth, cssHeight));
    const width = Math.max(1, Math.round(cssWidth * scale));
    const height = Math.max(1, Math.round(cssHeight * scale));
    if (canvas.width !== width) canvas.width = width;
    if (canvas.height !== height) canvas.height = height;
    gl.viewport(0, 0, gl.drawingBufferWidth, gl.drawingBufferHeight);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    const hasObjectLines = objectLineStreams.some(({ vertices }) => vertices.length);
    const hasLidar = lidarVisible && lidarPoints?.byteLength;
    project(width / height);
    renderMotion(cssWidth, cssHeight);
    if (!packed?.shown && !hasObjectLines && !hasLidar) return;
    gl.useProgram(resources.program);
    gl.uniformMatrix4fv(resources.matrix, false, matrix);
    gl.uniform1f(resources.opacity, 1);
    if (packed && (packed.cubes.count || packed.unknownCubes.count)) {
      gl.bindBuffer(gl.ARRAY_BUFFER, resources.cubeVertices);
      gl.enableVertexAttribArray(resources.vertex);
      gl.vertexAttribPointer(resources.vertex, 4, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, resources.cubeIndices);
      if (packed.unknownCubes.count && unknownOpacity > 0) {
        // At full opacity, unknown cubes participate in the same depth test
        // and depth writes as the other opaque cubes.
        const translucent = unknownOpacity < 1;
        if (translucent) {
          gl.depthMask(false);
          gl.enable(gl.BLEND);
        }
        bindStream(resources.unknownCubes, 1);
        gl.uniform1f(resources.opacity, unknownOpacity);
        resources.drawCubes(gl.TRIANGLES, 36, gl.UNSIGNED_BYTE, 0, packed.unknownCubes.count);
        if (translucent) {
          gl.uniform1f(resources.opacity, 1);
          gl.disable(gl.BLEND);
          gl.depthMask(true);
        }
      }
      if (packed.cubes.count) {
        bindStream(resources.cubes, 1);
        resources.drawCubes(gl.TRIANGLES, 36, gl.UNSIGNED_BYTE, 0, packed.cubes.count);
      }
    }
    if (hasLidar) renderLidar(scale);
    if (hasObjectLines) renderObjectLines();
  }

  function draw() {
    if (pendingDraw) return;
    pendingDraw = true;
    window.requestAnimationFrame(render);
  }

  function reset() {
    camera.target = [0, 0, 0];
    camera.yaw = -Math.PI / 3;
    camera.pitch = Math.PI / 4;
    camera.zoom = 1;
    draw();
  }

  function top() {
    camera.yaw = Math.PI; // Match the slice: +X up, +Y left.
    camera.pitch = Math.PI / 2;
    draw();
  }

  let drag = null;
  canvas.style.touchAction = 'none';
  canvas.addEventListener('contextmenu', event => event.preventDefault());
  canvas.addEventListener('pointerdown', event => {
    if (drag || (event.button !== 0 && event.button !== 2)) return;
    drag = { pointer: event.pointerId, x: event.clientX, y: event.clientY, pan: event.button === 2 };
    canvas.setPointerCapture(event.pointerId);
  });
  canvas.addEventListener('pointermove', event => {
    if (!drag || event.pointerId !== drag.pointer) return;
    const dx = event.clientX - drag.x;
    const dy = event.clientY - drag.y;
    drag.x = event.clientX;
    drag.y = event.clientY;
    if (drag.pan || event.shiftKey) {
      const height = Math.max(1, canvas.clientHeight);
      const distance = distanceAt(Math.max(1, canvas.clientWidth) / height);
      const scale = 2 * distance * tanHalfFov / height;
      const { right, up } = basis();
      for (let i = 0; i < 3; i++) camera.target[i] += scale * (dy * up[i] - dx * right[i]);
    } else {
      camera.yaw -= dx * .007;
      camera.pitch = Math.max(-Math.PI / 2, Math.min(Math.PI / 2, camera.pitch + dy * .007));
    }
    draw();
  });
  for (const name of ['pointerup', 'pointercancel', 'lostpointercapture']) {
    canvas.addEventListener(name, event => {
      if (drag && drag.pointer === event.pointerId) drag = null;
    });
  }
  canvas.addEventListener('wheel', event => {
    event.preventDefault();
    const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? canvas.clientHeight : 1;
    camera.zoom = Math.max(.025, Math.min(30, camera.zoom * Math.exp(event.deltaY * unit * .001)));
    draw();
  }, { passive: false });
  if (window.ResizeObserver) new window.ResizeObserver(draw).observe(canvas);
  window.addEventListener('resize', draw);
  canvas.addEventListener('webglcontextlost', event => {
    event.preventDefault();
    resources = null;
  });
  canvas.addEventListener('webglcontextrestored', () => {
    try {
      resources = createResources();
      upload();
      uploadLidar();
      uploadObjectLines();
      draw();
    } catch {
      resources = null;
    }
  });
  draw();
  return { update, setObjectLines, setUnknownOpacity, setLidarPoints, draw, reset, top };
}
