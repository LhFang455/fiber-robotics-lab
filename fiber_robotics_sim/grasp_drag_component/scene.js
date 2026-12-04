// Orthonormal axes shared by WebGL, the projected fallback, and pointer movement.
const fingerColors = ["#ffb98b", "#78dce2", "#afc5ff", "#e4a6cc", "#b7dea0"];
function graspScene(stage, solid, overlay, repaint) {
  const T = window.THREE, ink = overlay.getContext("2d");
  const unit = a => a.map(v => v / Math.hypot(...a));
  const dot = (a,b) => a.reduce((sum,v,i) => sum+v*b[i],0);
  const eye = unit([3.2,-3.6,6.7]), right = unit([eye[2],0,-eye[0]]);
  const up = [eye[1]*right[2], eye[2]*right[0]-eye[0]*right[2], -eye[1]*right[0]];
  let renderer, scene, camera, can, links, canMesh, data, axis;
  let width, height, scale, originX, originY, extent, silhouette;
  const project = p => [originX + scale * dot(p,right), originY - scale * dot(p,up)];
  const direction = () => [scale*right[axis], -scale*up[axis]];
  try { if (T) renderer = new T.WebGLRenderer({canvas:solid, alpha:true, antialias:true}); } catch (_) {}
  function fallback() { renderer = null; solid.hidden = true; stage.dataset.mode = "2d"; }
  if (renderer) {
    stage.dataset.mode = "3d";
    scene = new T.Scene();
    camera = new T.OrthographicCamera(-1,1,1,-1,0.1,100);
    camera.position.set(...eye).multiplyScalar(40); camera.lookAt(0,0,0);
    renderer.setClearColor(0,0);
    scene.add(new T.HemisphereLight(0xf0fdff,0x89919b,1.6));
    const sun = new T.DirectionalLight(0xffedcc,1.6);
    sun.position.set(4,-2,8); scene.add(sun);
    solid.addEventListener("webglcontextlost", e => { e.preventDefault(); fallback(); repaint(); });
  } else fallback();

  function mesh(geometry, color) {
    return new T.Mesh(geometry,new T.MeshStandardMaterial({color,metalness:0.22,roughness:0.55}));
  }
  function build() {
    const outline = new T.Shape();
    outline.moveTo(-1.12,-.43); outline.quadraticCurveTo(-.94,-.93,-.46,-.98); outline.lineTo(.58,-.93);
    outline.quadraticCurveTo(.96,-.82,1.04,-.48); outline.lineTo(1.04,.52); outline.quadraticCurveTo(.9,.91,.52,1);
    outline.lineTo(-.42,.96); outline.quadraticCurveTo(-.94,.87,-1.12,.43); outline.closePath();
    const palm = mesh(new T.ExtrudeGeometry(outline,{depth:.48,bevelThickness:.1,bevelSize:.1,bevelSegments:3}),0x507281);
    palm.position.z = -.24; scene.add(palm);
    can = new T.Group(); scene.add(can);
    canMesh = mesh(new T.CylinderGeometry(data.radius,data.radius,2*data.half_height,48),0xe6a253);
    can.add(canMesh);
    for (const sign of [-1,1]) {
      const rim = mesh(new T.TorusGeometry(data.radius,.027,8,48),0xffda9e);
      rim.rotation.x = Math.PI/2; rim.position.y = sign*data.half_height; can.add(rim);
    }
    links = data.radii.map(chain => chain.map(radius => {
      const bone = mesh(new T.CylinderGeometry(radius,radius,1,16),0x87a9b4);
      const joint = mesh(new T.SphereGeometry(radius,14,10),0x698791);
      const tip = mesh(new T.SphereGeometry(radius,14,10),0x698791);
      scene.add(bone,joint,tip); return {bone,joint,tip};
    }));
  }
  function configure(payload, activeAxis) {
    data = payload; axis = activeAxis;
    if (renderer && !can) build();
    extent = [Infinity,-Infinity,Infinity,-Infinity];
    function include(p, pad) {
      const x = dot(p,right), y = dot(p,up);
      extent[0]=Math.min(extent[0],x-pad); extent[1]=Math.max(extent[1],x+pad);
      extent[2]=Math.min(extent[2],y-pad); extent[3]=Math.max(extent[3],y+pad);
    }
    include([0,0,0],1.55);
    for (const f of data.frames) {
      include(f.center,Math.hypot(data.radius,data.half_height));
      for (const chain of f.joints) for (const p of chain) include(p,.2);
    }
    resize();
  }
  function resize() {
    if (!data) return;
    width=stage.clientWidth; height=stage.clientHeight;
    if (!width || !height) return;
    scale = Math.min((width-35)/(extent[1]-extent[0]),(height-56)/(extent[3]-extent[2]));
    originX=width/2-scale*(extent[0]+extent[1])/2;
    originY=(height+20)/2+scale*(extent[2]+extent[3])/2;
    const ratio=Math.min(devicePixelRatio || 1,2);
    overlay.width=Math.round(width*ratio); overlay.height=Math.round(height*ratio);
    ink.setTransform(ratio,0,0,ratio,0,0);
    if (renderer) {
      camera.left=-originX/scale; camera.right=(width-originX)/scale;
      camera.top=originY/scale; camera.bottom=(originY-height)/scale; camera.updateProjectionMatrix();
      renderer.setPixelRatio(ratio); renderer.setSize(width,height,false);
    }
  }
  function drawSolid(frame) {
    can.position.set(...frame.center);
    frame.joints.forEach((points,i) => links[i].forEach(({bone,joint,tip},j) => {
      joint.position.set(...points[j]); tip.position.set(...points[j+1]);
      const direction = new T.Vector3().subVectors(tip.position,joint.position);
      bone.scale.y=direction.length();
      bone.position.copy(joint.position).lerp(tip.position,.5);
      bone.quaternion.setFromUnitVectors(new T.Vector3(0,1,0),direction.normalize());
      bone.material.color.set(frame.contacts[i]?.link === j+1 ? fingerColors[i] : "#88a7b3");
    }));
    renderer.render(scene,camera);
  }
  function drawPlan(frame) {
    const palm=[[-1.12,-.85,0],[1,-.92,0],[1,1,0],[-1.12,.85,0]].map(project);
    ink.beginPath(); palm.forEach(([x,y],i) => i?ink.lineTo(x,y):ink.moveTo(x,y)); ink.closePath();
    ink.fillStyle="#496a79"; ink.fill();
    frame.joints.forEach((points,i) => {
      for (let j=1;j<points.length;j++) {
        ink.beginPath(); ink.moveTo(...project(points[j-1])); ink.lineTo(...project(points[j]));
        ink.lineCap="round"; ink.lineWidth=2*scale*data.radii[i][j-1];
        ink.strokeStyle=frame.contacts[i]?.link === j ? fingerColors[i] : "#7995a2"; ink.stroke();
      }
    });
    // Convex silhouette of the cylinder, with the same projection as its drag hit target.
    const path = new Path2D();
    const normals = Array.from({length:48},(_,i) => [Math.cos(i*Math.PI/24),Math.sin(i*Math.PI/24)]);
    normals.forEach(([nx,ny],i) => {
      const v=right.map((t,k)=>nx*t-ny*up[k]), radial=Math.hypot(v[0],v[2]);
      const p=project([frame.center[0]+data.radius*v[0]/radial,
        frame.center[1]+Math.sign(v[1])*data.half_height,frame.center[2]+data.radius*v[2]/radial]);
      if (i) path.lineTo(...p); else path.moveTo(...p);
    });
    path.closePath(); silhouette=path;
    ink.fillStyle="#c18a49db"; ink.fill(path); ink.lineWidth=1.5; ink.strokeStyle="#ffda9e"; ink.stroke(path);
  }
  function draw(frame) {
    if (!scale) return;
    ink.clearRect(0,0,width,height);
    if (renderer) drawSolid(frame); else drawPlan(frame);
    const [a,b]=[data.frames[0],data.frames[60]].map(f=>project(f.center));
    ink.beginPath(); ink.moveTo(...a); ink.lineTo(...b); ink.setLineDash([4,6]);
    ink.strokeStyle="#ffdfaa80"; ink.lineWidth=1; ink.stroke(); ink.setLineDash([]);
    ink.font='600 12px "Segoe UI",sans-serif'; ink.textAlign="center"; ink.textBaseline="middle";
    ink.fillStyle="#ffdfaa"; ink.fillText("+"+"XYZ"[axis],b[0]+5,b[1]-12);
    frame.contacts.forEach((c,i) => {
      if (!c) return;
      const [x,y]=project(c.xyz);
      ink.beginPath(); ink.arc(x,y,6.5,0,2*Math.PI); ink.fillStyle=fingerColors[i]; ink.fill();
      ink.strokeStyle="#193342"; ink.lineWidth=1.3; ink.stroke(); ink.fillStyle="#132b38"; ink.fillText(i+1,x,y);
    });
  }
  function hit(x,y) {
    if (!data) return false;
    if (renderer) {
      const ray = new T.Raycaster();
      ray.setFromCamera(new T.Vector2(x/width*2-1,1-y/height*2),camera);
      return ray.intersectObject(canMesh).length>0;
    }
    ink.save(); ink.resetTransform();
    const inside=silhouette && ink.isPointInPath(silhouette,x,y);
    ink.restore(); return inside;
  }
  return {configure,resize,draw,hit,direction,project};
}
