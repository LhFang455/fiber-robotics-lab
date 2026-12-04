// The physical model has one coordinate. Beam cross-section and marker heights are illustrative.
function createBeam(stage, solid, overlay, redraw) {
  const T = window.THREE;
  const ink = overlay.getContext("2d");
  let renderer, scene, camera, sensors;
  let width, height, pixelsPerMm, sensorPositions = [], length;
  const beamDepth = 36;
  const beamHeight = 38;
  function usePlan() {
    renderer = null;
    solid.hidden = true;
    stage.dataset.mode = "2d";
  }
  try {
    if (T) renderer = new T.WebGLRenderer({canvas:solid, alpha:true, antialias:true});
  } catch (_) { /* The axial drag works in the plan view as well. */ }
  if (renderer) {
    stage.dataset.mode = "3d";
    scene = new T.Scene();
    camera = new T.OrthographicCamera();
    camera.near = 0.1;
    camera.far = 1600;
    renderer.setClearColor(0, 0);
    scene.add(new T.HemisphereLight(0xf1fbff, 0x6f838f, 1.5));
    const sun = new T.DirectionalLight(0xfff0d8, 1.65);
    sun.position.set(-120, 260, 300);
    scene.add(sun);
    sensors = new T.Group();
    scene.add(sensors);
    solid.addEventListener("webglcontextlost", e => { e.preventDefault(); usePlan(); redraw(); });
  } else {
    usePlan();
  }

  function mesh(geometry, color) {
    return new T.Mesh(geometry, new T.MeshStandardMaterial({color, metalness:0.22, roughness:0.6}));
  }
  function flange(y, thickness, depth) {
    const block = mesh(new T.BoxGeometry(length, thickness, depth), 0x527986);
    const edges = new T.LineSegments(new T.EdgesGeometry(block.geometry),
      new T.LineBasicMaterial({color:0x8aa6ae, transparent:true, opacity:0.62}));
    block.add(edges);
    block.position.set(length / 2, y, 0);
    scene.add(block);
  }
  function setData(payload) {
    if (renderer && !length) {
      length = payload.length_mm;
      flange(0, beamHeight - 6, 10);
      flange(beamHeight / 2, 6, beamDepth);
      flange(-beamHeight / 2, 6, beamDepth);
    }
    length = payload.length_mm;
    if (renderer && (sensorPositions.length !== payload.sensor_mm.length ||
        sensorPositions.some((value, i) => value !== payload.sensor_mm[i]))) {
      for (const ring of [...sensors.children]) {
        sensors.remove(ring);
        ring.geometry.dispose();
        ring.material.dispose();
      }
      for (const x of payload.sensor_mm) {
        const sensor = mesh(new T.BoxGeometry(10, 6, 24), 0xa7c4cb);
        sensor.position.set(x, beamHeight / 2 + 6, 0);
        sensors.add(sensor);
      }
    }
    sensorPositions = payload.sensor_mm;
    resize();
  }
  function resize() {
    width = stage.clientWidth;
    height = stage.clientHeight;
    if (!width || !height || !length) return;
    const pad = Math.min(53, Math.max(43, width * 0.085));
    pixelsPerMm = (width - pad * 2) / length;
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    overlay.width = Math.round(width * ratio);
    overlay.height = Math.round(height * ratio);
    ink.setTransform(ratio, 0, 0, ratio, 0, 0);
    if (!renderer) return;
    renderer.setPixelRatio(ratio);
    renderer.setSize(width, height, false);
    camera.position.set(length / 2 + 165, 240, 480);
    camera.lookAt(length / 2, 0, 0);
    camera.updateMatrixWorld();
    // Match the projected beam-axis scale to the slider, even in the oblique view.
    const scale = pixelsPerMm / camera.matrixWorld.elements[0];
    camera.left = -width / (2 * scale);
    camera.right = -camera.left;
    camera.top = (height / 2 + 11) / scale;
    camera.bottom = camera.top - height / scale;
    camera.updateProjectionMatrix();
  }
  const screenX = x => (width - length * pixelsPerMm) / 2 + x * pixelsPerMm;
  function screenY(x, y, z) {
    const point = new T.Vector3(x, y, z).project(camera);
    return (1 - point.y) * height / 2;
  }
  function line(x1, y1, x2, y2, color, dash = []) {
    ink.beginPath();
    ink.setLineDash(dash);
    ink.strokeStyle = color;
    ink.moveTo(x1, y1);
    ink.lineTo(x2, y2);
    ink.stroke();
    ink.setLineDash([]);
  }
  function draw(position, reference, changes, handle, active) {
    if (!pixelsPerMm) return;
    ink.clearRect(0, 0, width, height);
    const topAt = x => renderer ? screenY(x, beamHeight/2 + 9, 0) : height/2 - 13;
    const footAt = x => renderer ? screenY(x, -beamHeight/2 - 3, beamDepth/2) : height/2 + 13;
    const x0 = screenX(0), x1 = screenX(length);
    if (!renderer) {
      const top = topAt(0), foot = footAt(0);
      ink.fillStyle = "#4c7380";
      ink.fillRect(x0, top, x1-x0, foot-top);
      ink.strokeStyle = "#90a9ae";
      ink.strokeRect(x0, top, x1-x0, foot-top);
    }
    ink.font = '11px "Segoe UI", sans-serif';
    ink.textAlign = "center";
    for (let i = 0; i < sensorPositions.length; i++) {
      const x = screenX(sensorPositions[i]);
      const top = topAt(sensorPositions[i]);
      const delta = changes[i];
      const color = Math.abs(delta) < 0.005 ? "#a7c4cb" : delta > 0 ? "#ffad6a" : "#69d1e6";
      if (renderer) sensors.children[i].material.color.set(color);
      else {
        ink.fillStyle = color;
        ink.fillRect(x-3, top+2, 6, footAt(sensorPositions[i])-top-4);
      }
      const labelY = Math.max(top - 11, 44);
      ink.fillStyle = color;
      ink.fillText("F" + (i+1), x, labelY);
    }
    if (renderer) renderer.render(scene, camera);
    const ruler = Math.min(height-21, Math.max(footAt(0), footAt(length)) + 26);
    line(x0, ruler, x1, ruler, "#68828f");
    ink.fillStyle = "#c0d2da";
    for (let tick = 0; tick <= 4; tick++) {
      const mm = length * tick / 4, x = screenX(mm);
      line(x, ruler-3, x, ruler+3, "#9ab0ba");
      ink.fillText(tick === 4 ? mm + " mm" : mm, x, ruler + 16);
    }
    const refX = screenX(reference);
    line(refX, topAt(reference)-2, refX, ruler-2, "#debbff", [4,3]);
    const x = screenX(position), top = topAt(position), gripY = Math.max(66, top - 38);
    line(x, gripY, x, top+2, active ? "#ffc383" : "#a9bbc5");
    ink.beginPath();
    ink.arc(x, top+2, 4, 0, Math.PI*2);
    ink.fillStyle = active ? "#ffc383" : "#a9bbc5";
    ink.fill();
    handle.style.left = x + "px";
    handle.style.top = gripY + "px";
  }
  return {setData, resize, draw, mmPerPixel: () => 1 / pixelsPerMm};
}
