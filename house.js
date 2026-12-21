import * as T from './vendor/three.module.min.js';

const box=document.querySelector('#houseStage');
const canvas=document.querySelector('#houseCanvas');
const pins=document.querySelector('#housePins');
const toggle=document.querySelector('#showPins');
const camera=new T.OrthographicCamera(-1,1,1,-1,.1,160);
const stage=new T.Scene();
const reduced=matchMedia('(prefers-reduced-motion: reduce)');
let renderer,mesh,targets,angles,azimuth,elevation,zoom,drag,visible=false,waiting=false;
const clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
const axis=new T.Vector3();
function unpack(buf,info){
  const geometry=new T.BufferGeometry();
  const v=new Int16Array(buf,0,info.count*5),t=new Uint16Array(buf,0,info.count*5);
  const positions=new Float32Array(info.count*3),uv=new Float32Array(info.count*2);
  for(let i=0;i<info.count;i++){
    for(let j=0;j<3;j++) positions[3*i+j]=v[5*i+j]*.001;
    uv[2*i]=t[5*i+3]/65535;
    uv[2*i+1]=t[5*i+4]/65535;
  }
  geometry.setAttribute('position',new T.BufferAttribute(positions,3));
  geometry.setAttribute('uv',new T.BufferAttribute(uv,2));
  geometry.setIndex(new T.BufferAttribute(new Uint16Array(buf,info.count*10,info.faces*3),1));
  geometry.computeBoundingBox();
  return geometry;
}

// All three image stems start at the projected camera centers. Arrange the
// images left to right, moving only their edges if a pair would overlap.
function arrange(points,w,h){
  const gap=w<500?7:22;
  const width=Math.min(w*.285,268);
  const centerY=w<550 ? 26+width*.25 : 42+width*.25;
  const margin=width/2+gap;
  const order=points.map((p,i)=>({...p,i})).sort((a,b)=>a.x-b.x);
  const pitch=Math.min(w*.315,Math.max(width+gap,w*.289));
  const xs=order.map((p,i)=>w/2+(i-1)*pitch);
  // Keep the row symmetrical at rest. Follow the pins as the model rotates.
  const limit=width*.455;
  xs[1]=clamp(clamp(xs[1],order[1].x-limit,order[1].x+limit),margin+width+gap,w-margin-width-gap);
  xs[0]=clamp(clamp(xs[0],order[0].x-limit,order[0].x+limit),margin,xs[1]-width-gap);
  xs[2]=clamp(clamp(xs[2],order[2].x-limit,order[2].x+limit),xs[1]+width+gap,w-margin);
  pins.style.setProperty('--card',width+'px');
  order.forEach((p,rank)=>{
    const pin=pins.children[p.i];
    const y=Math.max(centerY+width*.3,p.y);
    pin.style.left=p.x+'px';
    pin.style.top=y+'px';
    pin.style.setProperty('--dx',(xs[rank]-p.x)+'px');
    pin.style.setProperty('--rise',(y-centerY)+'px');
    pin.style.setProperty('--wait',(.22+rank*.26)+'s');
  });
}
function draw(){
  if(!mesh || !renderer || !box.clientWidth) return;
  const w=box.clientWidth,h=box.clientHeight;
  const center=mesh.geometry.boundingBox.getCenter(new T.Vector3());
  const dir=axis.set(Math.sin(azimuth)*Math.cos(elevation),Math.sin(elevation),Math.cos(azimuth)*Math.cos(elevation));
  camera.position.copy(center).addScaledVector(dir,55);
  camera.lookAt(center);
  camera.updateMatrixWorld();
  const bounds=new T.Box3();
  const attribute=mesh.geometry.attributes.position;
  const p=new T.Vector3();
  for(let i=0;i<attribute.count;i++){
    p.fromBufferAttribute(attribute,i).applyMatrix4(camera.matrixWorldInverse);
    bounds.expandByPoint(p);
  }
  const s=bounds.getSize(new T.Vector3()),mid=bounds.getCenter(new T.Vector3());
  const full=box.classList.contains('meshOnly');
  const pad=full?20:Math.min(w*.145,134)+(w<550?65:100);
  const foot=w<550?68:47;
  const scale=zoom*Math.min((w-36)/s.x,(h-pad-foot)/s.y);
  const baseline=(h+pad-foot)*.5;
  camera.left=mid.x-w*.5/scale; camera.right=mid.x+w*.5/scale;
  camera.top=mid.y+baseline/scale; camera.bottom=camera.top-h/scale;
  camera.updateProjectionMatrix();
  renderer.render(stage,camera);
  if(!full) arrange(targets.map(pt=>{
    p.copy(pt).project(camera);
    return {x:(1+p.x)*w*.5,y:(1-p.y)*h*.5};
  }),w,h);
}
function size(){
  if(!renderer || !box.clientWidth) return;
  renderer.setSize(box.clientWidth,box.clientHeight,false);
  draw();
}
new ResizeObserver(size).observe(box);
function replay(){
  if(!mesh)return;
  waiting=!visible;
  zoom=1;
  box.classList.remove('lifting','meshOnly');
  toggle.setAttribute('aria-pressed','true');
  draw();
  if(waiting)return;
  void pins.offsetWidth;
  box.classList.add('lifting');
  if(!reduced.matches){
    const grid=document.querySelector('.sampleGrid');
    grid.animate([{opacity:0,transform:'translateY(14px)'},{opacity:1,transform:'none'}],
      {duration:620,delay:1450,fill:'backwards',easing:'ease-out'});
  }
}
new IntersectionObserver(entries=>{
  visible=entries.at(-1).intersectionRatio>=.35;
  if(visible && waiting) replay();
},{threshold:.35}).observe(box);
function home(){
  [azimuth,elevation]=angles;
  zoom=1;
  size();
}
export function highlight(target){
  [...pins.children].forEach((el,i)=>{
    el.classList.toggle('targetPin',Number(el.dataset.camera)===target);
  });
}
let generation=0;
export async function displayHouse(info,base,onOpen){
  const token=++generation;
  if(!renderer){
    renderer=new T.WebGLRenderer({canvas,alpha:true,antialias:true});
    renderer.setPixelRatio(Math.min(devicePixelRatio,2));
    renderer.localClippingEnabled=true;
  }
  const [buffer,texture]=await Promise.all([
    fetch(base+'scene.bin').then(r=>{if(!r.ok)throw Error(r.status);return r.arrayBuffer()}),
    new T.TextureLoader().loadAsync(base+'atlas.webp')
  ]);
  if(token!==generation){texture.dispose();return}
  if(mesh){
    stage.remove(mesh);mesh.geometry.dispose();mesh.material.map.dispose();mesh.material.dispose();
  }
  const geometry=unpack(buffer,info);
  texture.flipY=false;texture.colorSpace=T.SRGBColorSpace;
  texture.anisotropy=Math.min(renderer.capabilities.getMaxAnisotropy(),8);
  const b=geometry.boundingBox;
  const cut=b.min.y+(b.max.y-b.min.y)*.64;
  const material=new T.MeshBasicMaterial({map:texture,clippingPlanes:[new T.Plane(new T.Vector3(0,-1,0),cut)]});
  mesh=new T.Mesh(geometry,material);
  stage.add(mesh);
  targets=info.pairs.map(([i])=>{const [x,y,z]=info.points[i];return new T.Vector3(x,-y,-z)});
  angles=info.angle;
  pins.replaceChildren(...info.pairs.map(([i])=>{
    const id=String(i).padStart(2,'0'),pin=document.createElement('div');
    pin.className='housePin';
    pin.dataset.camera=i;
    const button=document.createElement('button');
    button.setAttribute('aria-label','Panorama '+id);
    button.setAttribute('aria-haspopup','dialog');
    button.innerHTML='<img width="352" height="176" alt="" src="'+base+id+'.webp"><span>View '+id+'</span>';
    button.onclick=()=>onOpen(i);
    pin.append(button);
    return pin;
  }));
  box.classList.remove('meshOnly');
  home();
  replay();
}
canvas.onpointerdown=e=>{
  if(!mesh)return;
  canvas.setPointerCapture(e.pointerId);
  drag={x:e.clientX,y:e.clientY,a:azimuth,b:elevation};
  box.classList.add('turning');
};
canvas.onpointermove=e=>{
  if(!drag || !canvas.hasPointerCapture(e.pointerId))return;
  azimuth=drag.a-(e.clientX-drag.x)*.007;
  elevation=clamp(drag.b+(e.clientY-drag.y)*.005,.32,1.46);
  draw();
};
canvas.onlostpointercapture=()=>{drag=null;box.classList.remove('turning')};
canvas.onkeydown=e=>{
  if(!mesh || !['ArrowLeft','ArrowRight','ArrowUp','ArrowDown'].includes(e.key)) return;
  e.preventDefault();
  azimuth+=e.key==='ArrowRight' ? .12 : e.key==='ArrowLeft' ? -.12 : 0;
  elevation=clamp(elevation+(e.key==='ArrowUp' ? .08 : e.key==='ArrowDown' ? -.08 : 0),.32,1.46);
  draw();
};
toggle.onclick=()=>{
  if(!mesh)return;
  if(box.classList.contains('meshOnly')) replay();
  else{box.classList.add('meshOnly');toggle.setAttribute('aria-pressed','false');zoom=1;draw()}
};
document.querySelector('#replayHouse').onclick=replay;
document.querySelector('#houseHome').onclick=()=>{if(mesh){home();replay()}};
document.querySelector('#houseIn').onclick=()=>{if(!mesh)return;
  zoom=Math.min(2.4,zoom*1.16);
  if(zoom>1){
    box.classList.add('meshOnly');
    toggle.setAttribute('aria-pressed','false');
  }
  draw()};
document.querySelector('#houseOut').onclick=()=>{zoom=Math.max(.65,zoom/1.16);draw()};
