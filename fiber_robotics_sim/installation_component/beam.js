/* Geometry comes from the model centerline. Positive offsets follow the
   outside of a positive bend. Section thickness is exaggerated for picking. */
function makeCutaway(stage, webgl, section, referenceCanvas) {
  const T = window.THREE;
  let renderer;
  try {
    if (T) renderer = new T.WebGLRenderer({canvas: webgl, alpha: true, antialias: true});
  } catch (_) { /* The cross-section supports the same controls without WebGL. */ }
  const ctx = section.getContext("2d");
  let points = [], body, fiber, scene, camera, fallback = !renderer;
  let width = 0, height = 0, offset = 0, fiberColor = "#ffad57";
  let yaw = 0.23, pitch = 0.30;
  const halfDepth = 0.79, halfHeight = 2.30, spread = 0.54, front = halfDepth + 0.12;
  const isFallback = () => fallback;

  function showCanvas() {
    webgl.hidden = fallback;
    section.hidden = !fallback;
  }
  showCanvas();
  if (renderer) {
    renderer.setClearColor(0x000000, 0);
    scene = new T.Scene();
    camera = new T.OrthographicCamera(-1, 1, 1, -1, 0.1, 100);
    scene.add(new T.HemisphereLight(0xf4fcff, 0x7b96a2, 1.35));
    const light = new T.DirectionalLight(0xfff3db, 1.65);
    light.position.set(-3, 7, 9);
    scene.add(light);
    webgl.addEventListener("webglcontextlost", event => {
      event.preventDefault();
      fallback = true;
      showCanvas();
      stage.dispatchEvent(new Event("viewchange"));
    });
  }

  function at(t, d, z) {
    const scaled = Math.max(0, Math.min(1, t)) * (points.length - 1);
    const i = Math.min(points.length - 2, Math.floor(scaled));
    const a = points[i], b = points[i + 1], u = scaled - i;
    const x = a.x + (b.x - a.x) * u, y = a.y + (b.y - a.y) * u;
    const nx = a.nx + (b.nx - a.nx) * u, ny = a.ny + (b.ny - a.ny) * u;
    return new T.Vector3(x + nx * d * spread, y + ny * d * spread, z);
  }

  function dispose(group) {
    if (!group) return;
    scene.remove(group);
    group.traverse(obj => {
      if (obj.geometry) obj.geometry.dispose();
      if (obj.material) obj.material.dispose();
    });
  }

  function strip(group, corners, color) {
    const positions = [], indices = [];
    for (const [i, [a, b]] of corners.entries()) {
      positions.push(a.x, a.y, a.z, b.x, b.y, b.z);
      const k = i * 2;
      if (i > 0) indices.push(k - 2, k - 1, k, k, k - 1, k + 1);
    }
    const geometry = new T.BufferGeometry();
    geometry.setAttribute("position", new T.Float32BufferAttribute(positions, 3));
    geometry.setIndex(indices);
    geometry.computeVertexNormals();
    group.add(new T.Mesh(geometry, new T.MeshStandardMaterial({
      color, roughness: 0.8, metalness: 0.07, side: T.DoubleSide
    })));
  }

  function line(group, vertices, color, dashed = false) {
    const material = dashed
      ? new T.LineDashedMaterial({color, dashSize: 0.12, gapSize: 0.09})
      : new T.LineBasicMaterial({color});
    const object = new T.Line(new T.BufferGeometry().setFromPoints(vertices), material);
    if (dashed) object.computeLineDistances();
    group.add(object);
  }

  function along(d, z) {
    return points.map((_, i) => at(i / (points.length - 1), d, z));
  }

  function buildBody() {
    dispose(body);
    body = new T.Group();
    const surfaces = [
      [-halfHeight, -halfDepth, -halfHeight, halfDepth, 0x668e99],
      [halfHeight, halfDepth, halfHeight, -halfDepth, 0x537881],
      [-halfHeight, halfDepth, 0, halfDepth, 0x466b78],
      [0, halfDepth, halfHeight, halfDepth, 0x31505e],
      [halfHeight, -halfDepth, -halfHeight, -halfDepth, 0x3a5967],
      [0, halfDepth - 0.01, 0, front + 0.10, 0xa2bab8],
    ];
    for (const [da, za, db, zb, color] of surfaces) {
      const edgeA = along(da, za), edgeB = along(db, zb);
      strip(body, edgeA.map((p, i) => [p, edgeB[i]]), color);
    }
    for (const t of [0, 1]) {
      strip(body, [-halfHeight, halfHeight].map(d =>
        [at(t, d, -halfDepth), at(t, d, halfDepth)]), 0x6c8890);
      line(body, [at(t, 0, -halfDepth), at(t, 0, front + 0.11)], 0xd9e5e1);
    }
    line(body, along(0, front + 0.11), 0xe9f1ec, true);
    for (const d of [-halfHeight, halfHeight]) {
      line(body, along(d, halfDepth + 0.012), 0x9cbdc3);
    }
    scene.add(body);
  }

  function rebuildFiber() {
    if (fallback || !points.length) return;
    dispose(fiber);
    fiber = new T.Group();
    const path = new T.CatmullRomCurve3(along(offset, front + 0.18));
    fiber.add(new T.Mesh(new T.TubeGeometry(path, 60, 0.044, 7, false),
      new T.MeshBasicMaterial({color: fiberColor})));
    // Short axial gratings at the three sensor positions.
    for (const t of [0.25, 0.5, 0.75]) {
      for (let n = -2; n <= 2; n++) {
        const u = t + 0.0039 * n;
        line(fiber, [at(u, offset - 0.1, front + 0.21),
          at(u, offset + 0.1, front + 0.21)], 0xfff5da);
      }
    }
    scene.add(fiber);
  }

  function fit() {
    if (fallback || !points.length || !width || !height) return;
    const center = new T.Box3().setFromPoints(along(0, 0)).getCenter(new T.Vector3());
    const direction = new T.Vector3(Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch),
      Math.cos(yaw) * Math.cos(pitch));
    camera.position.copy(center).addScaledVector(direction, 27);
    camera.lookAt(center);
    camera.updateMatrixWorld();
    const bounds = new T.Box2();
    for (const d of [-halfHeight, halfHeight]) {
      for (const z of [-halfDepth, front + 0.24]) {
        for (const vertex of along(d, z)) {
          const p = vertex.applyMatrix4(camera.matrixWorldInverse);
          bounds.expandByPoint(new T.Vector2(p.x, p.y));
        }
      }
    }
    const center2 = bounds.getCenter(new T.Vector2()), size = bounds.getSize(new T.Vector2());
    const pixelsPerUnit = Math.min((width - 40) / size.x, (height - 85) / size.y);
    camera.left = center2.x - width / (2 * pixelsPerUnit);
    camera.right = center2.x + width / (2 * pixelsPerUnit);
    camera.top = center2.y + height / (2 * pixelsPerUnit);
    camera.bottom = center2.y - height / (2 * pixelsPerUnit);
    camera.updateProjectionMatrix();
  }

  function setGeometry(samples) {
    const span = samples.reduce((total, p, i) =>
      total + (i ? Math.hypot(p[0] - samples[i-1][0], p[1] - samples[i-1][1]) : 0), 0);
    points = samples.map(([x, y], i) => {
      const prev = samples[Math.max(0, i-1)], next = samples[Math.min(samples.length-1, i+1)];
      const dx = next[0]-prev[0], dy = next[1]-prev[1], norm = Math.hypot(dx, dy);
      return {x: x * 10 / span, y: y * 10 / span, nx: dy / norm, ny: -dx / norm};
    });
    if (!fallback) { buildBody(); rebuildFiber(); fit(); }
  }

  function project(t, d) {
    if (fallback) {
      return {x: width * (0.12 + t * 0.76), y: height * 0.50 + d * (height - 100) / 5};
    }
    const p = at(t, d, front + 0.18).project(camera);
    return {x: (p.x + 1) * width / 2, y: (1 - p.y) * height / 2};
  }

  function drawSection() {
    const p = (t, d) => project(t, d);
    const first = p(0, -halfHeight), last = p(1, halfHeight), middle = p(0, 0);
    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = "#456674"; ctx.fillRect(first.x, first.y, last.x-first.x, middle.y-first.y);
    ctx.fillStyle = "#324e5b"; ctx.fillRect(first.x, middle.y, last.x-first.x, last.y-middle.y);
    ctx.strokeStyle = "#95b0b6"; ctx.lineWidth = 1;
    ctx.strokeRect(first.x, first.y, last.x-first.x, last.y-first.y);
    function stroke(a, b, color, thickness, dash) {
      ctx.beginPath(); ctx.strokeStyle = color; ctx.lineWidth = thickness; ctx.setLineDash(dash);
      ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke(); ctx.setLineDash([]);
    }
    stroke(middle, p(1, 0), "#e9f1ec", 1.5, [5, 4]);
    stroke(p(0, offset), p(1, offset), fiberColor, 3, []);
    for (const t of [0.25, 0.5, 0.75]) {
      for (let i = -2; i <= 2; i++) {
        const u = t + 0.005 * i;
        stroke(p(u, offset-0.10), p(u, offset+0.10), "#fff5da", 1, []);
      }
    }
  }

  function resize() {
    width = stage.clientWidth; height = stage.clientHeight;
    if (!width || !height) return;
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    if (fallback) {
      section.width = Math.round(width * ratio); section.height = Math.round(height * ratio);
      ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    } else {
      renderer.setPixelRatio(ratio); renderer.setSize(width, height, false); fit();
    }
  }

  function drawReference(nominal) {
    referenceCanvas.hidden = nominal == null;
    if (referenceCanvas.hidden) return;
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.round(width * ratio), h = Math.round(height * ratio);
    if (referenceCanvas.width !== w) referenceCanvas.width = w;
    if (referenceCanvas.height !== h) referenceCanvas.height = h;
    const ink = referenceCanvas.getContext("2d");
    ink.setTransform(ratio, 0, 0, ratio, 0, 0);
    ink.clearRect(0, 0, width, height);
    // Project the calibrated path on the cut face. Screen-space dashes keep
    // it visible over a coincident fiber while the gaps expose the live color.
    ink.beginPath();
    for (let i = 0; i < points.length; i++) {
      const p = project(i / (points.length - 1), nominal);
      if (i === 0) ink.moveTo(p.x, p.y);
      else ink.lineTo(p.x, p.y);
    }
    ink.strokeStyle = "#ff9be5"; ink.lineWidth = 2; ink.setLineDash([10, 7]); ink.stroke();
    const marker = project(0.85, nominal), radius = 5;
    ink.setLineDash([]); ink.beginPath();
    ink.moveTo(marker.x, marker.y-radius); ink.lineTo(marker.x+radius, marker.y);
    ink.lineTo(marker.x, marker.y+radius); ink.lineTo(marker.x-radius, marker.y);
    ink.closePath(); ink.fillStyle = "#10202e"; ink.fill(); ink.stroke();
  }

  return {
    setGeometry, resize, project, isFallback,
    setFiber(d, color) {
      if (d === offset && color === fiberColor) return;
      offset = d; fiberColor = color; rebuildFiber();
    },
    orbit(dx, dy) {
      yaw = Math.max(-0.8, Math.min(0.8, yaw + dx * 0.009));
      pitch = Math.max(-0.65, Math.min(0.65, pitch + dy * 0.009));
      fit();
    },
    draw(nominal) {
      if (!points.length || !width || !height) return;
      if (fallback) drawSection();
      else renderer.render(scene, camera);
      drawReference(nominal);
    }
  };
}
