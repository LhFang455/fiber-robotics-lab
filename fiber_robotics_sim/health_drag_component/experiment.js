(() => {
  const el = id => document.getElementById(id);
  const stage = el("beam"), handle = el("defect");
  const words = {
    zh: {beam:"机械臂梁段 · 三维", plan:"机械臂梁段 · 俯视", reference:"虚线对照", slider:"梁上缺陷设定位置",
      title:"各测点波长漂移 Δλ", location:"位置 mm", ref:"对照 pm", current:"当前 pm", change:"变化 pm",
      hint:"沿梁轴拖动 ↔，或用方向键移动 5 mm。松开后更新本页图表和导出数据。",
      difference:"变化量 = 当前 − 对照。橙色表示增大，蓝色表示减小。两组使用相同载荷、温度和噪声样本。",
      healthy:"健康基线 · 缺陷程度为零", unlocated:"尚未形成有效定位", estimate:"可疑位置", setting:"设定位置"},
    en: {beam:"Arm beam · 3D", plan:"Arm beam · plan view", reference:"Dashed reference", slider:"Configured axial defect position",
      title:"Wavelength shift Δλ by sensor", location:"x (mm)", ref:"Ref. (pm)", current:"Now (pm)", change:"Change (pm)",
      hint:"Drag ↔ along the beam or use the arrow keys for 5 mm steps. Release to update the plots and exports.",
      difference:"Change = current − reference. Orange indicates an increase, blue a decrease. Both positions use the same load, temperature and noise sample.",
      healthy:"Healthy baseline · zero defect severity", unlocated:"No valid localization", estimate:"Suspected position", setting:"Set position"}
  };
  let view, payload, labels, position, reference, drag, assetReady, serial = 0, revision = 0;
  let rows = [], changeScale = 1;
  const post = (type, message) => window.parent.postMessage({isStreamlitMessage:true, type:"streamlit:" + type, ...message}, "*");
  const frameAt = x => payload.frames[x / payload.step_mm];
  const snap = x => Math.max(0, Math.min(payload.length_mm, Math.round(x / payload.step_mm) * payload.step_mm));
  const display = (value, signed=false) => {
    if (Math.abs(value) < 0.005) return "0.00";
    return (value < 0 ? "−" : signed ? "+" : "") + Math.abs(value).toFixed(2);
  };

  function prepareRows() {
    if (rows.length === payload.sensor_mm.length) return;
    const body = el("responses");
    body.replaceChildren();
    rows = payload.sensor_mm.map((_, i) => {
      const row = body.insertRow();
      row.insertCell().textContent = "F" + (i+1);
      return ["location","ref","current","change"].map(name => {
        const cell = row.insertCell();
        cell.className = name;
        return cell;
      });
    });
  }
  function draw() {
    if (!view || !payload) return;
    const frame = frameAt(position), before = frameAt(reference).wavelength_pm;
    const changes = frame.wavelength_pm.map((v,i) => v-before[i]);
    view.draw(position, reference, changes, handle, payload.severity > 0);
    el("mode").textContent = stage.dataset.mode === "3d" ? labels.beam : labels.plan;
    el("position").textContent = position + " mm";
    handle.setAttribute("aria-valuenow", String(position));
    handle.setAttribute("aria-valuetext", position + " mm");
    el("reference").textContent = labels.reference + " · " + reference + " mm";
    rows.forEach(([location, ref, now, delta], i) => {
      location.textContent = Number(payload.sensor_mm[i].toFixed(1));
      ref.textContent = display(before[i]);
      now.textContent = display(frame.wavelength_pm[i]);
      delta.textContent = display(changes[i], true);
      delta.dataset.sign = Math.abs(changes[i]) < 0.005 ? "zero" : changes[i] > 0 ? "positive" : "negative";
      delta.style.setProperty("--bar", (100 * Math.abs(changes[i]) / changeScale) + "%");
    });
    const estimate = frame.suspected_mm === null ? labels.unlocated
      : labels.estimate + " " + frame.suspected_mm.toFixed(1) + " ± " + frame.uncertainty_mm.toFixed(1) + " mm";
    el("diagnosis").textContent = payload.severity === 0 ? labels.healthy : labels.setting + " " + position + " mm · " + estimate;
  }
  function commit() {
    post("setComponentValue", {dataType:"json", value:{position_mm:position, event_id:Date.now() + "-" + (++serial)}});
  }
  handle.addEventListener("pointerdown", e => {
    if (!payload || drag || e.button !== 0) return;
    drag = {id:e.pointerId, x:e.clientX, start:position};
    handle.setPointerCapture(e.pointerId);
    handle.focus({preventScroll:true});
    handle.dataset.dragging = "true";
  });
  handle.addEventListener("pointermove", e => {
    if (!drag || drag.id !== e.pointerId) return;
    const next = snap(drag.start + (e.clientX - drag.x) * view.mmPerPixel());
    if (next !== position) { position = next; draw(); }
  });
  function finish(e) {
    if (!drag || drag.id !== e.pointerId) return;
    const start = drag.start;
    drag = null;
    handle.dataset.dragging = "false";
    if (e.type === "pointerup") {
      if (start !== position) commit();
    } else {
      position = start;
      draw();
    }
  }
  for (const name of ["pointerup","pointercancel","lostpointercapture"]) handle.addEventListener(name, finish);
  handle.addEventListener("keydown", e => {
    if (!payload || drag) return;
    const step = payload.step_mm * (e.shiftKey ? 5 : 1);
    const keys = {ArrowLeft:position-step, ArrowDown:position-step, ArrowRight:position+step,
      ArrowUp:position+step, Home:0, End:payload.length_mm};
    if (!(e.key in keys)) return;
    e.preventDefault();
    const next = snap(keys[e.key]);
    if (next !== position) { position = next; draw(); commit(); }
  });
  function resize() { if (view && payload) { view.resize(); draw(); } }
  async function render(event) {
    if (event.source !== window.parent || event.data?.type !== "streamlit:render") return;
    const version = ++revision, args = event.data.args, theme = event.data.theme;
    if (theme?.textColor) {
      document.documentElement.style.setProperty("--ink", theme.textColor);
      document.documentElement.style.setProperty("--muted", "color-mix(in srgb, var(--ink) 77%, transparent)");
    }
    if (!assetReady) assetReady = new Promise(resolve => {
      const script = document.createElement("script");
      script.src = args.three_asset;
      script.onload = script.onerror = resolve;
      document.head.appendChild(script);
    });
    await assetReady;
    if (version !== revision) return;
    if (!view) view = createBeam(stage, el("solid"), el("overlay"), resize);
    drag = null;
    handle.dataset.dragging = "false";
    payload = args.payload;
    reference = args.reference_mm;
    position = args.position_mm;
    labels = args.language === "en" ? words.en : words.zh;
    document.documentElement.lang = args.language === "en" ? "en" : "zh-CN";
    const before = frameAt(reference).wavelength_pm;
    changeScale = Math.max(0.005, ...payload.frames.map(frame =>
      Math.max(...frame.wavelength_pm.map((v, i) => Math.abs(v-before[i])))));
    view.setData(payload);
    prepareRows();
    handle.setAttribute("aria-label", labels.slider);
    handle.setAttribute("aria-valuemin", "0");
    handle.setAttribute("aria-valuemax", String(payload.length_mm));
    handle.setAttribute("aria-describedby", "hint");
    for (const [id, text] of [["table-title",labels.title],["location-head",labels.location],["ref-head",labels.ref],
      ["current-head",labels.current],["change-head",labels.change],["hint",labels.hint],["difference-note",labels.difference]]) {
      el(id).textContent = text;
    }
    draw();
  }
  new ResizeObserver(resize).observe(stage);
  let lastHeight = 0;
  new ResizeObserver(() => {
    const height = Math.ceil(document.querySelector("main").getBoundingClientRect().height);
    if (lastHeight !== height) { lastHeight = height; post("setFrameHeight", {height}); }
  }).observe(document.querySelector("main"));
  window.addEventListener("message", render);
  post("componentReady", {apiVersion:1});
})();
