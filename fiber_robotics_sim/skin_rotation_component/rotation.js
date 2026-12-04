(() => {
  const el=id=>document.getElementById(id);
  const stage=el("rotation-stage"), grips=[el("probe-a"),el("probe-b")];
  const words={
    zh:{webgl:"光学皮肤 · 三维视图",flat:"光学皮肤 · 二维俯视",direction:"双点连线方向",spacing:"探针间距",
      single:"单点",double:"双点",diff:"差值",mid:"中点单载",each:"双探针各",
      max:"通道最大绝对差",none:"各通道差异接近零",noAxis:"方向未定义",
      hint:"拖动 A 或 B 围绕中点旋转，松开后同步实验。聚焦视图后可用 ← / → 微调 1°。",
      coincident:"两枚探针在中点重合，旋转不会改变触点位置。",key:"双点减单点 · 橙色为正，蓝色为负，亮环标出所有最大绝对差通道。"},
    en:{webgl:"Optical skin · 3D view",flat:"Optical skin · 2D plan",direction:"Contact pair orientation",spacing:"Probe spacing",
      single:"Single",double:"Pair",diff:"Difference",mid:"Single at midpoint",each:"Each probe",
      max:"Largest absolute channel difference",none:"All channel differences are near zero",noAxis:"No orientation",
      hint:"Drag A or B around the midpoint. Release to update the experiment. Focus the view and use ← / → for 1° steps.",
      coincident:"Both probes coincide at the midpoint. Rotation leaves their contacts in place.",key:"Pair minus single · orange is positive, blue is negative. Rings mark all largest absolute differences."}
  };
  let view, assets, args, data, labels, frame, swap=false, drag, serial=0, cellRows=[];
  const send=(type,data)=>window.parent.postMessage({isStreamlitMessage:true,type:"streamlit:"+type,...data},"*");
  const contacts=()=>swap ? [frame.touches_mm[1],frame.touches_mm[0]] : frame.touches_mm;
  function pm(value,signed=false) {
    const magnitude=Math.abs(value);
    if (magnitude<1e-9) return "0.00";
    const number=magnitude>0 && magnitude<0.01 ? magnitude.toPrecision(2) : magnitude.toFixed(2);
    return (value<0?"−":signed && value>0?"+":"")+number;
  }
  function place(node,p) { node.style.left=p.x+"px"; node.style.top=p.y+"px"; }
  function makeRows(count) {
    if (cellRows.length===count) return;
    const body=el("channel-rows"); body.replaceChildren(); cellRows=[];
    for(let i=0;i<count;i++) {
      const row=body.insertRow(); row.dataset.index=i; row.insertCell().textContent=i+1;
      const cells=["single","double","delta"].map(name=>{
        const cell=row.insertCell(); cell.className=name; return cell;
      });
      cellRows.push({row,cells});
    }
  }

  function draw() {
    if (!view || !frame) return;
    const touches=contacts(), enabled=data.separation_mm>0;
    view.draw(frame,touches);
    const anchors=touches.map(([x,y])=>view.handle(x,y));
    // Stagger the grip labels along the projected pair if two touch targets overlap.
    const dx=anchors[1].x-anchors[0].x, dy=anchors[1].y-anchors[0].y, distance=Math.hypot(dx,dy);
    if (enabled && distance>0 && distance<35) {
      const extra=(35-distance)/2;
      for(const [i,sign] of [-1,1].entries()) {
        const active=anchors[i], shifted={x:active.x+sign*extra*dx/distance,y:active.y+sign*extra*dy/distance};
        const ink=el("overlay").getContext("2d"); ink.beginPath(); ink.moveTo(active.x,active.y);
        ink.lineTo(shifted.x,shifted.y); ink.lineWidth=1.5; ink.strokeStyle="#eefaff"; ink.stroke();
        anchors[i]=shifted;
      }
    }
    grips.forEach((node,i)=>place(node,anchors[i]));
    place(el("midpoint"),view.project((touches[0][0]+touches[1][0])/2,(touches[0][1]+touches[1][1])/2));
    grips[0].textContent=enabled?"A":"A/B"; grips[1].hidden=!enabled;
    stage.dataset.mode=view.currentMode();
    stage.setAttribute("aria-disabled",String(!enabled));
    stage.setAttribute("aria-valuenow",String(frame.angle_deg));
    const value=enabled?frame.angle_deg+"°":labels.noAxis;
    stage.setAttribute("aria-valuetext",value);
    el("angle-value").textContent=value;
    el("scene-mode").textContent=view.currentMode()==="3d"?labels.webgl:labels.flat;
    for (const angle of [0,90]) {
      const button=el("angle-"+angle); button.disabled=!enabled;
      button.setAttribute("aria-pressed",String(enabled && (frame.angle_deg%180===angle)));
    }
    const peaks=new Set(frame.peak_indices);
    el("peak-channels").textContent=peaks.size
      ? "FBG "+frame.peak_indices.map(i=>i+1).join(", ")+" · "+pm(frame.max_abs_pm)+" pm" : labels.none;
    cellRows.forEach(({row,cells},i)=>{
      row.dataset.peak=String(peaks.has(i));
      cells[0].textContent=pm(data.single_pm[i]);
      cells[1].textContent=pm(frame.double_pm[i]);
      cells[2].textContent=pm(frame.delta_pm[i],true);
    });
  }
  function commit() {
    send("setComponentValue",{dataType:"json",value:{angle_deg:frame.angle_deg,event_id:Date.now()+"-"+(++serial)}});
  }
  function choose(angle) {
    if (!frame || drag || !data.separation_mm || frame.angle_deg===angle) return;
    frame=data.frames[angle]; draw(); commit();
  }
  function resize() { if(view && frame) {view.dimensions(); draw();} }
  function load(src) {
    return new Promise(resolve=>{
      const script=document.createElement("script"); script.src=src;
      script.onload=script.onerror=resolve; document.head.appendChild(script);
    });
  }
  async function render(event) {
    if(event.source!==window.parent || event.data?.type!=="streamlit:render") return;
    args=event.data.args;
    const theme=event.data.theme;
    if(theme?.textColor) {
      document.documentElement.style.setProperty("--ink",theme.textColor);
      document.documentElement.style.setProperty("--muted","color-mix(in srgb, var(--ink) 77%, transparent)");
      document.documentElement.style.setProperty("--bg",theme.backgroundColor);
    }
    if(!assets) assets=load(args.three_asset);
    await assets;
    if(!view) view=createSkinPlate(stage,el("plate"),el("overlay"));
    labels=args.language==="en"?words.en:words.zh;
    document.documentElement.lang=args.language==="en"?"en":"zh-CN";
    if (!frame || args.angle_deg!==frame.angle_deg || data.separation_mm!==args.payload.separation_mm) swap=false;
    data=args.payload; frame=data.frames[args.angle_deg]; drag=null; stage.dataset.dragging="false";
    view.setData(data); makeRows(data.sensors.length);
    stage.setAttribute("aria-label",labels.direction);
    el("peak-heading").textContent=labels.max; el("channel-key").textContent=labels.key;
    el("single-head").textContent=labels.single+" (pm)"; el("double-head").textContent=labels.double+" (pm)";
    el("delta-head").textContent="Δ (pm)";
    el("delta-head").title=labels.diff;
    el("load").textContent=labels.mid+" "+data.total_force_n+" N · "+labels.each+" "+Number((data.total_force_n/2).toPrecision(6))+" N";
    el("spacing").textContent=labels.spacing+" "+data.separation_mm+" mm";
    el("hint").textContent=data.separation_mm>0?labels.hint:labels.coincident;
    draw();
  }

  function distanceToSegment(p,a,b) {
    const dx=b.x-a.x, dy=b.y-a.y;
    const t=Math.max(0,Math.min(1,((p.x-a.x)*dx+(p.y-a.y)*dy)/(dx*dx+dy*dy||1)));
    return Math.hypot(p.x-a.x-t*dx,p.y-a.y-t*dy);
  }
  stage.addEventListener("pointerdown",event=>{
    if(!frame || !data.separation_mm || !event.isPrimary || event.button!==0) return;
    const touches=contacts(), bounds=stage.getBoundingClientRect();
    let i=grips.indexOf(event.target);
    if(i<0) {
      const p={x:event.clientX-bounds.left,y:event.clientY-bounds.top};
      const distances=touches.map(([x,y])=>distanceToSegment(p,view.project(x,y),view.handle(x,y)));
      const pick=Math.min(...distances);
      if(pick>(event.pointerType==="touch"?24:13)) return;
      i=distances.indexOf(pick);
    }
    drag={id:event.pointerId,index:i,x:event.clientX,y:event.clientY,contact:touches[i],
      cx:(touches[0][0]+touches[1][0])/2,cy:(touches[0][1]+touches[1][1])/2,
      startFrame:frame,startSwap:swap};
    stage.focus({preventScroll:true}); stage.setPointerCapture(event.pointerId); stage.dataset.dragging="true";
  });
  stage.addEventListener("pointermove",event=>{
    if(!drag || event.pointerId!==drag.id) return;
    const g=drag,[dx,dy]=view.physicalDelta(event.clientX-g.x,event.clientY-g.y);
    const x=g.contact[0]+dx, y=g.contact[1]+dy;
    // Close to the midpoint the direction of a pair is numerically ambiguous.
    if(Math.hypot(x-g.cx,y-g.cy)<data.separation_mm*0.015) return;
    const degrees=Math.atan2(y-g.cy,x-g.cx)*180/Math.PI;
    let angle=(Math.round(degrees)%180+180)%180;
    if(angle===0 && frame.angle_deg>90) angle=180;
    frame=data.frames[angle];
    const distances=frame.touches_mm.map(p=>Math.hypot(p[0]-x,p[1]-y));
    swap=g.index!==(distances[0]<=distances[1]?0:1);
    draw();
  });
  function finish(event) {
    if(!drag || event.pointerId!==drag.id) return;
    const g=drag; drag=null; stage.dataset.dragging="false";
    if(event.type!=="pointerup") {frame=g.startFrame; swap=g.startSwap; draw();return;}
    if(g.startFrame.angle_deg!==frame.angle_deg) commit();
  }
  for(const name of ["pointerup","pointercancel","lostpointercapture"]) stage.addEventListener(name,finish);
  stage.addEventListener("keydown",ev=>{
    if(!frame || !data.separation_mm) return;
    const delta=ev.shiftKey?10:1, a=frame.angle_deg;
    const keys={ArrowRight:a+delta,ArrowUp:a+delta,ArrowLeft:a-delta,ArrowDown:a-delta,Home:0,End:180};
    if(!(ev.key in keys)) return;
    ev.preventDefault();choose(Math.max(0,Math.min(180,keys[ev.key])));
  });
  for(const angle of [0,90]) el("angle-"+angle).onclick=()=>choose(angle);
  stage.addEventListener("skin-mode-change",resize);
  new ResizeObserver(resize).observe(stage);
  let lastHeight=0;
  new ResizeObserver(()=>{
    const h=Math.ceil(document.querySelector("main").getBoundingClientRect().height);
    if(h!==lastHeight){lastHeight=h;send("setFrameHeight",{height:h});}
  }).observe(document.querySelector("main"));
  window.addEventListener("message",render);
  send("componentReady",{apiVersion:1});
})();
