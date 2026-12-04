// Plate coordinates, probe distances and the inverse pointer transform all use mm.
function createSkinPlate(stage, canvas, overlay) {
  const T = window.THREE, ink = overlay.getContext("2d");
  let renderer;
  try {
    if (T) renderer = new T.WebGLRenderer({canvas, antialias:true, alpha:true});
  } catch (_) { /* The projected plate remains interactive without WebGL. */ }
  let fallback = !renderer, world, camera, plateGroup, probes = [];
  let data, width, height, scale, originX, originY, vertical, rise, probeHeight;
  let markerRadius, thickness;
  const currentMode = () => fallback ? "2d" : "3d";
  if (renderer) {
    renderer.setClearColor(0x000000, 0);
    world = new T.Scene();
    world.add(new T.HemisphereLight(0xf4ffff, 0x8297ae, 1.7));
    const light = new T.DirectionalLight(0xffead7, 2.0);
    light.position.set(-0.5,-0.8,1.5); world.add(light);
    camera = new T.OrthographicCamera(-1,1,1,-1,0.1,1500);
    canvas.addEventListener("webglcontextlost", event => {
      event.preventDefault(); fallback = true; canvas.hidden = true;
      stage.dispatchEvent(new Event("skin-mode-change"));
    });
  }
  canvas.hidden = fallback;

  function project(x, y, z = 0) {
    return {x: originX + (x-data.width_mm/2)*scale,
      y: originY - ((y-data.height_mm/2)*vertical + z*rise)*scale};
  }
  function physicalDelta(dx, dy) {
    return [dx/scale, -dy/(vertical*scale)];
  }
  function dimensions() {
    width = stage.clientWidth; height = stage.clientHeight;
    if (!width || !height || !data) return;
    vertical = fallback ? 1 : 0.80;
    rise = Math.sqrt(1-vertical*vertical);
    scale = Math.min((width-78)/data.width_mm,
      (height-104)/(vertical*data.height_mm + rise*(probeHeight+thickness)));
    originX = width/2; originY = height/2 + (probeHeight-thickness)*rise*scale/2;
    const ratio = Math.min(window.devicePixelRatio || 1,2);
    overlay.width = Math.round(width*ratio); overlay.height = Math.round(height*ratio);
    ink.setTransform(ratio,0,0,ratio,0,0);
    if (fallback) return;
    renderer.setPixelRatio(ratio); renderer.setSize(width,height,false);
    const cx = data.width_mm/2, cy = data.height_mm/2;
    camera.position.set(cx,cy-rise*500,vertical*500);
    camera.up.set(0,vertical,rise); camera.lookAt(cx,cy,0);
    camera.left = -originX/scale; camera.right = (width-originX)/scale;
    camera.top = originY/scale; camera.bottom = -(height-originY)/scale;
    camera.updateProjectionMatrix();
  }

  function buildPlate() {
    if (fallback) return;
    if (plateGroup) {
      world.remove(plateGroup); plateGroup.traverse(o => { o.geometry?.dispose(); o.material?.dispose(); });
    }
    plateGroup = new T.Group(); world.add(plateGroup);
    function mesh(group, geometry, color, x,y,z, metallic = 0) {
      const object = new T.Mesh(geometry,new T.MeshStandardMaterial({color,metalness:metallic,roughness:0.65}));
      object.position.set(x,y,z); group.add(object); return object;
    }
    const w=data.width_mm, h=data.height_mm;
    mesh(plateGroup,new T.BoxGeometry(w,h,thickness*.70),0x285065,w/2,h/2,-thickness*.65);
    mesh(plateGroup,new T.BoxGeometry(w,h,thickness*.30),0x487b83,w/2,h/2,-thickness*.15);
    const vertices=[];
    for (let i=0;i<=8;i++) {
      vertices.push(0,h*i/8,0.025, w,h*i/8,0.025, w*i/8,0,0.025, w*i/8,h,0.025);
    }
    const grid=new T.BufferGeometry(); grid.setAttribute("position",new T.Float32BufferAttribute(vertices,3));
    plateGroup.add(new T.LineSegments(grid,new T.LineBasicMaterial({color:0x75a0a7,transparent:true,opacity:.43})));
    probes=[0x80a9c4,0x90a1ae].map(color => {
      const group = new T.Group(); plateGroup.add(group);
      const r = markerRadius*.95;
      function cylinder(top, bottom, length, z, material) {
        const geom = new T.CylinderGeometry(top,bottom,length,20); geom.rotateX(Math.PI/2);
        mesh(group,geom,material,0,0,z,0.35);
      }
      cylinder(r*.68,r*.14,probeHeight*.42,probeHeight*.21,0xd9edf5);
      cylinder(r,r,probeHeight*.58,probeHeight*.71,color);
      return group;
    });
  }
  function setData(payload) {
    const rebuild = !data || data.width_mm!==payload.width_mm || data.height_mm!==payload.height_mm;
    data = payload;
    const shortest = Math.min(data.width_mm,data.height_mm);
    probeHeight = shortest*.23; thickness = shortest*.052; markerRadius = shortest*.029;
    if (rebuild) buildPlate();
    dimensions();
  }

  function stroke(a,b,color,lineWidth=1,dash=[]) {
    ink.beginPath(); ink.moveTo(a.x,a.y); ink.lineTo(b.x,b.y);
    ink.strokeStyle=color; ink.lineWidth=lineWidth; ink.setLineDash(dash); ink.stroke(); ink.setLineDash([]);
  }
  function circle(p,r,fill,edge,lineWidth=1) {
    ink.beginPath(); ink.arc(p.x,p.y,r,0,2*Math.PI);
    if (fill) {ink.fillStyle=fill; ink.fill();}
    if (edge) {ink.strokeStyle=edge; ink.lineWidth=lineWidth; ink.stroke();}
  }
  function label(text,x,y,align="center") {
    ink.font='600 11px "Segoe UI",sans-serif'; ink.textAlign=align; ink.textBaseline="middle";
    ink.strokeStyle="#123140"; ink.lineWidth=3; ink.lineJoin="round"; ink.strokeText(text,x,y);
    ink.fillStyle="#f6fbfc"; ink.fillText(text,x,y);
  }
  function drawFlatPlate() {
    const w=data.width_mm, h=data.height_mm, tl=project(0,h), br=project(w,0);
    ink.fillStyle="#38636e"; ink.fillRect(tl.x,tl.y,br.x-tl.x,br.y-tl.y);
    ink.strokeStyle="#9ec0c7"; ink.lineWidth=1.4; ink.strokeRect(tl.x,tl.y,br.x-tl.x,br.y-tl.y);
    for(let i=1;i<8;i++) {
      stroke(project(w*i/8,0),project(w*i/8,h),"#547b86");
      stroke(project(0,h*i/8),project(w,h*i/8),"#547b86");
    }
  }
  function draw(frame, touches) {
    if (!data || !width) return;
    ink.clearRect(0,0,width,height);
    if (fallback) drawFlatPlate();
    else {
      touches.forEach(([x,y],i) => { probes[i].position.set(x,y,0); probes[i].visible=i===0 || data.separation_mm>0; });
      renderer.render(world,camera);
    }
    const xy = touches.map(([x,y])=>project(x,y));
    const mid={x:(xy[0].x+xy[1].x)/2,y:(xy[0].y+xy[1].y)/2};
    if (data.separation_mm>0) {
      ink.beginPath(); ink.ellipse(mid.x,mid.y,scale*data.separation_mm/2,scale*data.separation_mm*vertical/2,0,0,Math.PI*2);
      ink.strokeStyle="#d5e4e98a"; ink.lineWidth=1; ink.setLineDash([3,5]); ink.stroke(); ink.setLineDash([]);
      stroke(xy[0],xy[1],"#f4f1cb",1.25,[5,3]);
    }
    const peaks = new Set(frame.peak_indices);
    const r = Math.max(3,Math.min(8,markerRadius*scale));
    data.sensors.forEach(([x,y],i) => {
      const p=project(x,y), delta=frame.delta_pm[i];
      const mag=frame.max_abs_pm>0 && peaks.size ? Math.min(1,Math.abs(delta)/frame.max_abs_pm) : 0;
      const rgb=delta>0 ? [255,162,80] : [77,210,248], neutral=[117,143,151];
      const color="rgb("+neutral.map((v,k)=>Math.round(v+(rgb[k]-v)*mag)).join(",")+")";
      circle(p,r,color,"#152e38",1);
      if (peaks.has(i)) circle(p,r+2.3,null,"#fff2b6",2);
      label(String(i+1),p.x,p.y-r-6);
    });
    for (const p of xy) circle(p,3.2,"#fff3cf","#132d36",1);
    const corner=project(0,0);
    const a={x:corner.x-8,y:corner.y+12}, x={x:a.x+22,y:a.y}, y={x:a.x,y:a.y-18};
    stroke(a,x,"#f0dcc8",1.5); stroke(a,y,"#f0dcc8",1.5);
    stroke(x,{x:x.x-4,y:x.y-2},"#f0dcc8",1.5); stroke(y,{x:y.x+2,y:y.y+4},"#f0dcc8",1.5);
    label("X",x.x+8,x.y); label("Y",y.x,y.y-7);
  }
  return {setData,dimensions,draw,project,physicalDelta,currentMode,
    handle(x,y) {return project(x,y,probeHeight);}};
}
