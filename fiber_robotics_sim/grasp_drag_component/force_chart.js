// The scene, force traces and verified intervals use the same ordered sweep frames.
function createForceChart(colors) {
  const el = id => document.getElementById(id);
  const chart = el("force-chart");
  const top = 7, bottom = 98, left = 32;
  let frames, axis, peak, width, current = 30;
  let ranges = [];
  function svg(parent, tag, attributes) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
    parent.appendChild(node);
    return node;
  }
  const series = colors.map(color => {
    const line = svg(el("force-lines"), "polyline", {stroke:color});
    const dot = svg(el("force-dots"), "circle", {r:3.4, fill:color});
    const entry = document.createElement("span");
    entry.style.setProperty("--dot", color);
    const name = document.createTextNode("");
    const value = document.createElement("output");
    value.setAttribute("aria-live", "off");
    entry.append(name, value);
    el("force-values").appendChild(entry);
    return {line, dot, name, value};
  });
  const position = i => ((i - 30) / 10).toFixed(1);
  const x = i => left + i / (frames.length - 1) * (width - 12 - left);
  const y = force => bottom - force / peak * (bottom - top);

  function mark(i) {
    current = i;
    if (!frames || !width) return;
    const cursor = el("force-cursor");
    cursor.setAttribute("x1", x(i));
    cursor.setAttribute("x2", x(i));
    el("force-position").textContent = axis + " = " + position(i);
    series.forEach(({dot, value}, finger) => {
      const force = frames[i].forces[finger];
      dot.setAttribute("cx", x(i));
      dot.setAttribute("cy", y(force));
      value.textContent = force.toFixed(3);
    });
  }
  function layout() {
    width = chart.clientWidth;
    if (!frames || width <= left + 12) return;
    chart.setAttribute("viewBox", `0 0 ${width} 120`);
    const bands = el("held-bands"), grid = el("force-grid");
    bands.replaceChildren();
    grid.replaceChildren();
    for (const [start, end] of ranges) {
      // A single verified sample is a narrow mark, including at either endpoint.
      const bandWidth = Math.max(2, x(end) - x(start));
      const bandX = start === end ? Math.max(left, Math.min(x(start) - 1, x(frames.length-1) - 2)) : x(start);
      svg(bands, "rect", {x:bandX, y:top, width:bandWidth, height:bottom-top});
    }
    for (const force of [0, peak/2, peak]) {
      svg(grid, "line", {x1:left, x2:x(frames.length-1), y1:y(force), y2:y(force)});
      svg(grid, "text", {x:left-5, y:y(force)+4, "text-anchor":"end"}).textContent = String(force);
    }
    for (let i = 0; i < frames.length; i += 10) {
      svg(grid, "text", {x:x(i), y:bottom+16, "text-anchor":"middle"}).textContent = String((i-30)/10);
    }
    series.forEach(({line}, finger) => {
      line.setAttribute("points", frames.map((frame, i) => `${x(i)},${y(frame.forces[finger])}`).join(" "));
    });
    el("force-cursor").setAttribute("y1", top);
    el("force-cursor").setAttribute("y2", bottom);
    mark(current);
  }
  function configure(samples, activeAxis, labels) {
    frames = samples;
    axis = activeAxis;
    peak = Math.max(1, Math.ceil(Math.max(...frames.flatMap(frame => frame.forces))));
    ranges = [];
    frames.forEach((frame, i) => {
      if (!frame.held) return;
      if (!i || !frames[i-1].held) ranges.push([i, i]);
      else ranges[ranges.length-1][1] = i;
    });
    el("force-title").textContent = labels.chart;
    el("force-unit").textContent = labels.forceUnit;
    el("displacement-unit").textContent = axis + " " + labels.displacement;
    series.forEach(({name}, i) => { name.textContent = labels.names[i]; });
    const intervals = ranges.map(([start, end]) =>
      start === end ? position(start) : position(start) + " – " + position(end));
    el("held-ranges").textContent = labels.ranges + " · " + (intervals.join(" / ") || labels.noHeld);
    layout();
  }
  new ResizeObserver(() => { if (chart.clientWidth !== width) layout(); }).observe(chart);
  return {configure, mark};
}
