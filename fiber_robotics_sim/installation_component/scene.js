(() => {
  const node = id => document.getElementById(id);
  const stage = node("stage");
  const copy = {
    zh: {
      fiber: "FBG 光纤", neutral: "中性层", position: "安装偏置",
      reference: "标定位置", offsetError: "位置误差（实际 − 标定）", angleError: "角度误差（反演 − 真实）",
      strain: "光纤轴向应变", shift: "FBG 1 原始波长漂移", angle: "温补融合角",
      tension: "受拉", compression: "受压", unloaded: "零弯曲应变", onNeutral: "位于中性层",
      unknown: "不可反演", view: "纵向剖视 · 厚度放大", section: "二维纵剖面 · 厚度放大",
      hint: "拖动光纤或圆形手柄调整偏置，松开后同步到标定实验。拖动背景可旋转视角。",
      hint2d: "拖动光纤或圆形手柄调整偏置，松开后同步到标定实验。",
      keys: "聚焦视图后按 ← / → 微调，每步 0.05 mm。"
    },
    en: {
      fiber: "FBG fiber", neutral: "Neutral layer", position: "Mounting offset",
      reference: "Calibration position", offsetError: "Offset error (actual − calibrated)",
      angleError: "Angle error (estimated − true)",
      strain: "Fiber axial strain", shift: "FBG 1 raw wavelength shift", angle: "Compensated fused angle",
      tension: "Tension", compression: "Compression", unloaded: "Zero bending strain", onNeutral: "On neutral layer",
      unknown: "Unidentifiable", view: "Longitudinal cutaway · thickness enlarged",
      section: "2D longitudinal section · thickness enlarged",
      hint: "Drag the fiber or its handle to change the offset. Release to update the experiment. Drag the background to rotate.",
      hint2d: "Drag the fiber or its handle to change the offset. Release to update the experiment.",
      keys: "Focus the view and use ← / → for 0.05 mm steps."
    }
  };
  let view, load, args, labels, row, gesture, geometryKey, sequence = 0;
  let rowsByTick = new Map();

  function send(type, data) {
    window.parent.postMessage({isStreamlitMessage: true, type: "streamlit:" + type, ...data}, "*");
  }

  function signed(value, digits) {
    return (value < 0 ? "−" : value > 0 ? "+" : "") + Math.abs(value).toFixed(digits);
  }

  function offsetLabel(offset) {
    const tick = Math.round(offset * 20) / 20;
    if (Math.abs(tick - offset) < 1e-12) return signed(offset, 2);
    return (offset < 0 ? "−" : "+") + String(Number(Math.abs(offset).toPrecision(7)));
  }

  function update() {
    if (!view || !row) return;
    const d = row.offset_mm, strain = row.strain_ue;
    const status = d === 0 ? labels.onNeutral : strain > 0 ? labels.tension
      : strain < 0 ? labels.compression : labels.unloaded;
    const color = strain > 0 ? "#ffad57" : strain < 0 ? "#48d7ff" : "#b6f1ba";
    document.documentElement.style.setProperty("--fiber", color);
    node("fiber-label").textContent = labels.fiber + " · " + status;
    node("neutral-label").textContent = labels.neutral;
    node("strain-label").textContent = labels.strain;
    node("shift-label").textContent = labels.shift;
    node("angle-label").textContent = labels.angle;
    node("strain").textContent = signed(strain, 1) + " με";
    node("shift").textContent = signed(row.raw_shift_nm, 4) + " nm";
    node("angle").textContent = row.estimated_angle_deg == null ? labels.unknown
      : signed(row.estimated_angle_deg, 2) + "°";
    const nominal = args.calibrated_offset_mm;
    const locked = nominal != null;
    node("readings").dataset.locked = String(locked);
    node("reference-label").hidden = !locked;
    node("offset-comparison").hidden = !locked;
    node("angle-comparison").hidden = !locked;
    if (locked) {
      node("reference-label").textContent = labels.reference + " " + offsetLabel(nominal) + " mm";
      node("offset-error-label").textContent = labels.offsetError;
      node("angle-error-label").textContent = labels.angleError;
      node("offset-error").textContent = offsetLabel(row.offset_error_mm) + " mm";
      node("angle-error").textContent = row.error_deg == null ? labels.unknown : signed(row.error_deg, 2) + "°";
    }
    node("position").textContent = offsetLabel(d) + " mm";
    node("mode").textContent = view.isFallback() ? labels.section : labels.view;
    node("hint").textContent = (view.isFallback() ? labels.hint2d : labels.hint) + " " + labels.keys;
    stage.setAttribute("aria-label", labels.position);
    stage.setAttribute("aria-valuenow", String(d));
    stage.setAttribute("aria-valuetext", offsetLabel(d) + " mm · " + status);
    view.setFiber(d, color);
    view.draw(nominal);
    function place(element, p) {
      element.style.left = p.x + "px"; element.style.top = p.y + "px";
    }
    const handle = view.project(0.5, d), normal = view.project(0.5, d + 1);
    place(node("grip"), handle);
    node("grip").firstElementChild.style.transform =
      "rotate(" + (Math.atan2(normal.y-handle.y, normal.x-handle.x) - Math.PI / 2) + "rad)";
    place(node("grating"), view.project(0.25, d));
  }

  function resize() {
    if (!view) return;
    view.resize();
    update();
  }

  function loadThree(src) {
    return new Promise(resolve => {
      const script = document.createElement("script");
      script.src = src;
      script.onload = script.onerror = resolve;
      document.head.appendChild(script);
    });
  }

  async function render(event) {
    if (event.source !== window.parent || event.data?.type !== "streamlit:render") return;
    args = event.data.args;
    const theme = event.data.theme;
    if (theme?.textColor) {
      document.documentElement.style.setProperty("--ink", theme.textColor);
      document.documentElement.style.setProperty("--muted", "color-mix(in srgb, var(--ink) 78%, transparent)");
    }
    if (!load) load = loadThree(args.three_asset);
    await load;
    if (!view) view = makeCutaway(stage, node("webgl"), node("section"), node("reference-path"));
    labels = args.language === "en" ? copy.en : copy.zh;
    document.documentElement.lang = args.language === "en" ? "en" : "zh-CN";
    const key = JSON.stringify(args.centerline);
    if (key !== geometryKey) {
      view.setGeometry(args.centerline);
      geometryKey = key;
    }
    rowsByTick = new Map(args.rows.filter(r =>
      Math.abs(r.offset_mm * 20 - Math.round(r.offset_mm * 20)) < 1e-10
    ).map(r => [Math.round(r.offset_mm * 20), r]));
    const current = args.rows.find(r => r.offset_mm === args.offset_mm);
    row = current || rowsByTick.get(Math.round(args.offset_mm * 20));
    gesture = null;
    stage.dataset.grabbed = "false";
    resize();
  }

  function setTick(tick) {
    const selected = rowsByTick.get(Math.max(-40, Math.min(40, tick)));
    if (selected && row !== selected) { row = selected; update(); }
  }

  function commit() {
    send("setComponentValue", {dataType: "json", value: {
      offset_mm: row.offset_mm, event_id: Date.now() + "-" + (++sequence)
    }});
  }

  function pointer(event) {
    const rect = stage.getBoundingClientRect();
    return {x: event.clientX - rect.left, y: event.clientY - rect.top};
  }

  stage.addEventListener("pointerdown", event => {
    if (!row || !event.isPrimary || event.button !== 0) return;
    const start = pointer(event);
    let distance = Infinity, index = 0;
    for (let i = 0; i <= 80; i++) {
      const p = view.project(i / 80, row.offset_mm);
      const radius = Math.hypot(start.x - p.x, start.y - p.y);
      if (radius < distance) { distance = radius; index = i; }
    }
    const draggingFiber = distance <= (event.pointerType === "touch" ? 29 : 18);
    if (!draggingFiber && view.isFallback()) return;
    stage.focus({preventScroll: true});
    stage.setPointerCapture(event.pointerId);
    stage.dataset.grabbed = "true";
    const p = view.project(index / 80, row.offset_mm), q = view.project(index / 80, row.offset_mm + 1);
    gesture = {
      id: event.pointerId, start, previous: start, original: row, draggingFiber,
      dx: q.x - p.x, dy: q.y - p.y
    };
  });

  stage.addEventListener("pointermove", event => {
    if (!gesture || event.pointerId !== gesture.id) return;
    const p = pointer(event), g = gesture;
    if (g.draggingFiber) {
      const delta = ((p.x-g.start.x)*g.dx + (p.y-g.start.y)*g.dy) / (g.dx*g.dx + g.dy*g.dy);
      if (Math.hypot(p.x-g.start.x, p.y-g.start.y) >= 2 || row !== g.original)
        setTick(Math.round((g.original.offset_mm + delta) * 20));
    } else {
      view.orbit(p.x-g.previous.x, p.y-g.previous.y);
      update();
    }
    g.previous = p;
  });

  function finish(event) {
    if (!gesture || event.pointerId !== gesture.id) return;
    const g = gesture;
    gesture = null;
    stage.dataset.grabbed = "false";
    if (event.type !== "pointerup") { row = g.original; update(); return; }
    if (g.draggingFiber && row.offset_mm !== g.original.offset_mm) commit();
  }
  stage.addEventListener("pointerup", finish);
  stage.addEventListener("pointercancel", finish);
  stage.addEventListener("lostpointercapture", finish);

  stage.addEventListener("keydown", event => {
    if (!row || gesture) return;
    const tick = Math.round(row.offset_mm * 20);
    const keys = {ArrowRight: tick+1, ArrowUp: tick+1, ArrowLeft: tick-1, ArrowDown: tick-1,
      Home: -40, End: 40};
    if (!(event.key in keys)) return;
    event.preventDefault();
    const before = row.offset_mm;
    setTick(keys[event.key]);
    if (before !== row.offset_mm) commit();
  });
  stage.addEventListener("viewchange", resize);
  new ResizeObserver(resize).observe(stage);
  let lastHeight = 0;
  new ResizeObserver(() => {
    const height = Math.ceil(document.querySelector("main").getBoundingClientRect().height);
    if (height !== lastHeight) { lastHeight = height; send("setFrameHeight", {height}); }
  }).observe(document.querySelector("main"));
  window.addEventListener("message", render);
  send("componentReady", {apiVersion: 1});
})();
