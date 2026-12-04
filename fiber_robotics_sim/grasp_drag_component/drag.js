(() => {
  const el = id => document.getElementById(id);
  const stage=el("stage"), grip=el("grip");
  const copy={
    zh:{solid:"掌部近景 · 三维",plan:"掌部近景 · 投影",world:"物体偏移",axis:"物体移动轴",
      hint:"沿虚线拖动罐体或用方向键微调 0.1。曲线随拖动更新，松开后同步到主页面。",
      chart:"五指位移－接触力曲线", forceUnit:"FBG 反演接触力 (N)", displacement:"轴位移（模型单位）",
      ranges:"抓稳区间（步长 0.1）", noHeld:"无抓稳采样点",
      held:"FBG 已抓稳",free:"FBG 未抓稳",palm:"掌心",thumb:"拇指",others:"其余手指",on:"达标",off:"未达标",
      finger:"手指",link:"接触指节",point:"接触点 (x, y, z)",force:"反演力 (N)",none:"—",
      names:["拇指","食指","中指","无名指","小指"],
      note:"编号对应各指达到触觉阈值时的代表接触点。坐标由碰撞模型估算，使用掌部局部坐标和模型长度单位。"},
    en:{solid:"Palm close-up · 3D",plan:"Palm close-up · projection",world:"Object offset",axis:"Object movement axis",
      hint:"Drag the can along the dashed axis or use arrow keys for steps of 0.1. The curves follow the drag. Release to update the main page.",
      chart:"Finger contact force vs. displacement", forceUnit:"FBG contact force (N)", displacement:"displacement (model units)",
      ranges:"Verified ranges (step 0.1)", noHeld:"No verified samples",
      held:"FBG grasp verified",free:"FBG grasp unverified",palm:"Palm",thumb:"Thumb",others:"Other fingers",on:"met",off:"unmet",
      finger:"Finger",link:"Contact link",point:"Contact (x, y, z)",force:"FBG force (N)",none:"—",
      names:["Thumb","Index","Middle","Ring","Little"],
      note:"Numbers identify a representative contact for each finger above threshold. The collision model estimates these points in palm-local model units."}
  };
  let view, payload, axis, index, world, tick, labels, drag, runtime, revision=0, serial=0;
  const forceChart = createForceChart(fingerColors);
  const rows=Array.from({length:5},(_,i)=>{
    const row=el("fingers").insertRow(); row.style.setProperty("--dot",fingerColors[i]);
    return Array.from({length:4},()=>row.insertCell());
  });
  const post=(type,message)=>window.parent.postMessage({isStreamlitMessage:true,type:"streamlit:"+type,...message},"*");
  const bound=t=>Math.max(-30,Math.min(30,Math.round(t)));
  const number=(v,n)=> (Math.abs(v)<0.5*10**(-n) ? 0 : v).toFixed(n);
  function draw() {
    if (!view || !payload) return;
    const frame=payload.frames[tick+30];
    forceChart.mark(tick+30);
    view.draw(frame);
    const [gx,gy]=view.project(frame.center);
    grip.style.left=gx+"px"; grip.style.top=gy+"px";
    stage.setAttribute("aria-valuenow",String(tick/10));
    stage.setAttribute("aria-valuetext",axis+" "+number(tick/10,1));
    el("mode").textContent=stage.dataset.mode==="3d"?labels.solid:labels.plan;
    el("world").textContent=labels.world+" · "+world.map((v,i)=>"XYZ"[i]+" "+number(i===index?tick/10:v,1)).join("   ");
    el("status").textContent=frame.held?labels.held:labels.free;
    el("status").dataset.held=String(frame.held);
    const others=frame.contacts.slice(1).filter(Boolean).length;
    el("conditions").textContent=labels.palm+" "+number(frame.palm,3)+" N ("+
      (frame.palm>=payload.palm_threshold?labels.on:labels.off)+") · "+labels.thumb+" "+
      (frame.contacts[0]?labels.on:labels.off)+" · "+labels.others+" "+others+"/4 (≥ 2)";
    rows.forEach(([name,segment,point,force],i)=>{
      const c=frame.contacts[i];
      name.parentElement.dataset.contact=String(Boolean(c));
      name.textContent=(i+1)+" "+labels.names[i];
      segment.textContent=c ? c.link : labels.none;
      point.textContent=c ? c.xyz.map(v=>number(v,2)).join(", ") : labels.none;
      force.textContent=number(frame.forces[i],3);
    });
  }
  function commit() {
    post("setComponentValue",{dataType:"json",value:{axis,tick,event_id:Date.now()+"-"+(++serial)}});
  }
  function hits(e) {
    const rect=stage.getBoundingClientRect();
    return view?.hit(e.clientX-rect.left,e.clientY-rect.top);
  }
  stage.addEventListener("pointerdown",e=>{
    if (!payload || drag || e.button!==0 || !hits(e)) return;
    drag={id:e.pointerId,x:e.clientX,y:e.clientY,start:tick,axisVector:view.direction()};
    stage.setPointerCapture(e.pointerId);
    stage.focus({preventScroll:true}); stage.style.cursor="grabbing";
  });
  stage.addEventListener("pointermove",e=>{
    if (!drag) {stage.style.cursor=hits(e)?"grab":"default"; return;}
    if (drag.id!==e.pointerId) return;
    const [dx,dy]=drag.axisVector;
    const units=((e.clientX-drag.x)*dx+(e.clientY-drag.y)*dy)/(dx*dx+dy*dy);
    const next=bound(drag.start+10*units);
    if (next!==tick) {tick=next;draw();}
  });
  function finish(e) {
    if (!drag || drag.id!==e.pointerId) return;
    const start=drag.start; drag=null; stage.style.cursor="grab";
    if (e.type==="pointerup") {if (tick!==start) commit();}
    else {tick=start;draw();}
  }
  for (const name of ["pointerup","pointercancel","lostpointercapture"]) stage.addEventListener(name,finish);
  stage.addEventListener("keydown",e=>{
    if (!payload || drag) return;
    const step=e.shiftKey?5:1;
    const keys={ArrowRight:tick+step,ArrowUp:tick+step,ArrowLeft:tick-step,ArrowDown:tick-step,Home:-30,End:30};
    if (!(e.key in keys)) return;
    e.preventDefault();
    const next=bound(keys[e.key]); if(next!==tick){tick=next;draw();commit();}
  });
  function resize() {if(view && payload){view.resize();draw();}}
  async function render(event) {
    if(event.source!==window.parent || event.data?.type!=="streamlit:render") return;
    const version=++revision, args=event.data.args, theme=event.data.theme;
    if(theme?.textColor){
      document.documentElement.style.setProperty("--ink",theme.textColor);
      document.documentElement.style.setProperty("--muted","color-mix(in srgb, var(--ink) 75%, transparent)");
    }
    if(!runtime) runtime=new Promise(resolve=>{
      const script=document.createElement("script");script.src=args.three_asset;
      script.onload=script.onerror=resolve;document.head.appendChild(script);
    });
    await runtime;
    if(version!==revision)return;
    if(!view)view=graspScene(stage,el("solid"),el("overlay"),resize);
    drag=null;payload=args.payload;axis=args.axis;index="XYZ".indexOf(axis);world=args.world;
    tick=bound(world[index]*10);labels=args.language==="en"?copy.en:copy.zh;
    document.documentElement.lang=args.language==="en"?"en":"zh-CN";
    stage.setAttribute("aria-label",labels.axis+" "+axis);
    for(const id of ["hint","finger","link","point","force","note"])el(id).textContent=labels[id];
    forceChart.configure(payload.frames,axis,labels);
    view.configure(payload,index);draw();
  }
  new ResizeObserver(resize).observe(stage);
  let lastHeight=0;
  new ResizeObserver(()=>{
    const height=Math.ceil(document.querySelector("main").getBoundingClientRect().height);
    if(height!==lastHeight){lastHeight=height;post("setFrameHeight",{height});}
  }).observe(document.querySelector("main"));
  window.addEventListener("message",render);
  post("componentReady",{apiVersion:1});
})();
