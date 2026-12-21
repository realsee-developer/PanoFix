'use strict';
(() => {
  const $ = s => document.querySelector(s);
  const viewer = $('#viewer'), stage = $('#stage'), canvas = $('#panorama');
  const divider = $('#divider'), lens = $('#loupe'), fallback = $('.fallback');
  const stations = [...document.querySelectorAll('[data-scene]')];
  const poses = Object.fromEntries(stations.map(({dataset:d})=>[d.scene,[+d.yaw,+d.pitch]]));
  const labels = {seam:'Poisson render', raw:'Poisson render', restored:'PanoFix', gt:'Ground truth'};
  const path = (scene,key) => 'assets/synthetic/'+scene+'-'+(key==='seam'?'raw':key)+'.webp';
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  let sweep = 0;
  const stopSweep = () => cancelAnimationFrame(sweep);
  function reveal(){
    stopSweep();
    if (reduced.matches || viewer.dataset.mode!=='split' || viewer.classList.contains('solo')) return;
    const start=performance.now();
    function animate(now){
      const t=clamp((now-start)/1550,0,1);
      x=.46+.46*(1-t)**3;
      render();
      if(t<1) sweep=requestAnimationFrame(animate);
    }
    sweep=requestAnimationFrame(animate);
  }
  ['pointerdown','keydown'].forEach(evt=>document.addEventListener(evt,stopSweep,{passive:true}));
  const clamp = (n,min,max) => Math.max(min,Math.min(n,max));
  const rad = Math.PI/180;
  let active = stations[0].dataset.scene, sources = ['raw','restored'], yaw, pitch, zoom, x, y, radius;
  let draw, sequence = 0, rotating = false, time, frame, visible = true;

  // Both images use one camera ray, even when their ERP resolutions differ.
  function renderer(gl) {
    const program = gl.createProgram();
    function shader(type,source) {
      const s = gl.createShader(type);
      gl.shaderSource(s,source);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s,gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(s));
      gl.attachShader(program,s);
    }
    shader(gl.VERTEX_SHADER, 'attribute vec2 p; void main(){gl_Position=vec4(p,0.,1.);}');
    shader(gl.FRAGMENT_SHADER,`
      precision highp float;
      uniform vec2 size, angles, center;
      uniform float scale, radius;
      uniform sampler2D a,b;
      void main(){
        vec2 screen = gl_FragCoord.xy/size;
        vec2 q = (screen-.5)*size*scale;
        float c = cos(angles.y), s = sin(angles.y);
        float z = 1. - .25*q.x*q.x;
        vec3 d = vec3(q.x, q.y*c+s*z, c*z-q.y*s);
        vec2 uv = vec2(.5 + (atan(d.x,d.z)+angles.x)/6.28318530718,
                       .5 - atan(d.y,length(d.xz))/3.14159265359);
        uv.x = fract(uv.x);
        bool reveal = radius > 0. ? length((screen-center)*size)<radius : screen.x>center.x;
        gl_FragColor = reveal ? texture2D(b,uv) : texture2D(a,uv);
      }`);
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program,gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
    gl.useProgram(program);
    const attr = gl.getAttribLocation(program,'p');
    gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER,new Float32Array([-1,-1,3,-1,-1,3]),gl.STATIC_DRAW);
    gl.enableVertexAttribArray(attr);
    gl.vertexAttribPointer(attr,2,gl.FLOAT,false,0,0);
    const u = Object.fromEntries(['size','angles','center','scale','radius','a','b']
      .map(key => [key,gl.getUniformLocation(program,key)]));
    const textures = [gl.createTexture(),gl.createTexture()];
    return (images,w,h,px) => {
      if (images) images.forEach((image,i) => {
        gl.activeTexture(gl.TEXTURE0+i);
        gl.bindTexture(gl.TEXTURE_2D,textures[i]);
        gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.REPEAT);
        gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
        gl.texImage2D(gl.TEXTURE_2D,0,gl.RGB,gl.RGB,gl.UNSIGNED_BYTE,image);
        gl.uniform1i(i?u.b:u.a,i);
      });
      const W = Math.round(w*px), H = Math.round(h*px);
      if (canvas.width !== W || canvas.height !== H) { canvas.width=W; canvas.height=H; }
      gl.viewport(0,0,W,H);
      gl.uniform2f(u.size,W,H);
      gl.uniform2f(u.angles,yaw*rad,pitch*rad);
      gl.uniform2f(u.center,x,1-y);
      gl.uniform1f(u.radius,viewer.dataset.mode==='lens'?radius*px:0);
      gl.uniform1f(u.scale,3.25/Math.max(W,H*1.65)/zoom);
      gl.drawArrays(gl.TRIANGLES,0,3);
    };
  }

  // Keep the same comparison tools available without GPU texture access.
  function flat(images,w,h) {
    const height = Math.max(w/2,h)*zoom*1.5;
    [...fallback.children].forEach((el,i) => {
      if (images) el.style.backgroundImage='url("'+images[i].src+'")';
      el.style.backgroundSize='auto '+height+'px';
      el.style.backgroundPosition=(w/2-height*(1+yaw/180))+'px '+(50-pitch*.65)+'%';
    });
    fallback.lastElementChild.style.clipPath = viewer.dataset.mode==='lens'
      ? 'circle('+radius+'px at '+x*100+'% '+y*100+'%)' : 'inset(0 0 0 '+x*100+'%)';
  }
  function useFlat() {
    canvas.hidden=true;
    fallback.hidden=false;
    draw=flat;
  }
  function setup() {
    try {
      const gl = (location.protocol !== 'file:') && canvas.getContext('webgl',{alpha:false,antialias:false});
      if (!gl) return useFlat();
      draw = renderer(gl);
      canvas.hidden=false;
      fallback.hidden=true;
    } catch { useFlat(); }
  }
  function render(images) {
    const w = stage.clientWidth, h = stage.clientHeight;
    if (!w || !h) return;
    radius = Math.min(h*.32,w*.24);
    viewer.style.setProperty('--radius',radius+'px');
    viewer.style.setProperty('--x',x*100+'%');
    viewer.style.setProperty('--y',y*100+'%');
    divider.setAttribute('aria-valuenow',Math.round(x*100));
    $('#in').disabled=zoom>=2.5;
    $('#out').disabled=zoom<=.85;
    draw(images,w,h,Math.min(devicePixelRatio,2));
  }
  function reset(onTour=false){
    [yaw,pitch]=poses[active];
    zoom=.9; x=.46; y=.5;
    if(!onTour) rotate(false);
  }
  function updateLabels(){
    $('#wrapNote').hidden=sources[0]!=='seam';
    const solo=sources[0]===sources[1];
    viewer.classList.toggle('solo',solo);
    document.querySelectorAll('.modes button').forEach(btn=>btn.disabled=solo);
    const loupe=!solo && viewer.dataset.mode==='lens';
    ['.left','.right'].forEach((s,i) => {
      $(s).dataset.image=sources[i];
      $(s+' span').textContent=(loupe ? (i?'Lens · ':'Base · '):'')+labels[sources[i]];
    });
  }
  async function load(scene, onTour=false) {
    if (!onTour) rotate(false);
    stopSweep();
    const token=++sequence, pair=$('#compare').value.split(',');
    const loading=$('#loading');
    loading.textContent='Loading panorama…';
    if (!onTour) loading.hidden=false;
    try {
      const images=await Promise.all(pair.map(async key=>{
        const img=new Image();
        img.src=path(scene,key);
        await img.decode();
        return img;
      }));
      if (token!==sequence || (onTour && !rotating)) return;
      const changed=active!==scene;
      if (changed) { active=scene; reset(onTour); }
      if (sources[0]==='seam' && pair[0]!=='seam' && !changed) reset(onTour);
      if (pair[0]==='seam' && (changed || sources[0]!=='seam')) {
        yaw=180; pitch=0; zoom=1.8; x=.65; y=.5;
      }
      sources=pair;
      document.querySelectorAll('[data-scene]').forEach(el=>el.setAttribute('aria-pressed',el.dataset.scene===active));
      const current=stations.find(el=>el.dataset.scene===active);
      const i=stations.indexOf(current);
      const list=current.parentElement;
      list.scrollTo({left:current.offsetLeft-list.offsetLeft-(list.clientWidth-current.clientWidth)/2,behavior:reduced.matches?'instant':'smooth'});
      $('#counter').textContent=String(i+1).padStart(2,'0')+' / '+String(stations.length).padStart(2,'0');
      $('#point').textContent=current.querySelector('span').textContent;
      $('#exampleSplit').textContent='Realsee3D '+scene.replace('_',' / ')+' ('+current.dataset.split+' split).';
      updateLabels();
      try { render(images); } catch { useFlat(); render(images); }
      loading.hidden=true;
      if(onTour) startShot();
      if(token===1 && !location.hash) reveal();
    } catch {
      if (token!==sequence || (onTour && !rotating)) return;
      rotate(false);loading.hidden=false;
      loading.textContent='Could not load panorama. Select a scene to retry.';
    }
  }
  // Each stop starts from the current view, moves across the same rays, then
  // reveals the image on the right. Decode the next pair before switching.
  let shot,elapsed=0,count=0,preload=[],switching=false;
  function startShot(){
    elapsed=0;
    switching=false;
    const i=stations.findIndex(el=>el.dataset.scene===active);
    const next=stations[(i+1)%stations.length].dataset.scene;
    shot={yaw,x,zoom,next};
    preload=sources.map(key=>{
      const img=new Image();
      img.src=path(next,key);
      return img;
    });
    schedule();
  }
  function tick(now){
    if (!rotating || !visible || document.hidden || switching) return;
    elapsed+=Math.min(80,now-time);
    time=now;
    const t=Math.min(1,elapsed/6500);
    const ease=v=>.5-.5*Math.cos(Math.PI*clamp(v,0,1));
    const pan=ease(t);
    yaw=shot.yaw+pan*31;
    zoom=shot.zoom+.075*Math.sin(Math.PI*t)**2;
    if(viewer.dataset.mode==='split'){
      x=shot.x+(.94-shot.x)*ease(t/.22)-.88*ease((t-.24)/.52)+.4*ease((t-.82)/.18);
    }else{
      x=shot.x+(.21-shot.x)*ease(t/.22)+.55*ease((t-.22)/.58)-.26*ease((t-.8)/.2);
    }
    render();
    if(t===1){
      if(++count>=stations.length){rotate(false);return}
      switching=true;
      load(shot.next,true);
    }else frame=requestAnimationFrame(tick);
  }
  function schedule(){
    cancelAnimationFrame(frame);
    time=performance.now();
    if(rotating && !switching && visible && !document.hidden) frame=requestAnimationFrame(tick);
  }
  function rotate(on){
    if(rotating===on)return;
    rotating=on;
    const button=$('#rotate');
    button.setAttribute('aria-pressed',on);
    button.title=on?'Pause':'Cycle through viewpoints';
    button.setAttribute('aria-label',button.title);
    $('#rotate use').setAttribute('href',on?'#pause':'#play');
    if(on){count=0;startShot()}
    else {switching=false;preload=[];schedule()}
  }
  function walk(dx,dy){
    const speed=140/Math.max(stage.clientWidth,stage.clientHeight*1.54)/zoom;
    yaw=(yaw-dx*speed)%360;
    pitch=clamp(pitch+dy*speed,-85,85);
    render();
  }
  function magnify(factor){
    rotate(false);
    zoom=clamp(zoom*factor,.85,2.5);
    render();
  }
  function shift(dx,dy){
    x=clamp(x+dx,.015,.985);
    y=clamp(y+dy,.04,.96);
    render();
  }
  for (const el of [stage,divider,lens]){
    let dragging=null;
    el.onpointerdown=e=>{
      if (!e.isPrimary || e.button!==0) return;
      rotate(false);
      dragging=e;
      el.setPointerCapture(e.pointerId);
    };
    el.onlostpointercapture=()=>dragging=null;
    el.onpointermove=e=>{
      if (!dragging || e.pointerId!==dragging.pointerId) return;
      const dx=e.clientX-dragging.clientX,dy=e.clientY-dragging.clientY;
      dragging=e;
      if (el===stage) walk(dx,dy);
      else shift(dx/stage.clientWidth,el===lens?dy/stage.clientHeight:0);
    };
    el.onkeydown=e=>{
      const d={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]}[e.key];
      if (d){
        rotate(false);
        if (el===stage) walk(-d[0]*50,-d[1]*50);
        else shift(d[0]*.025,el===lens?d[1]*.04:0);
      } else if (['+','=','-'].includes(e.key)) magnify(e.key==='-'?1/1.2:1.2);
      else return;
      e.preventDefault();
    };
  }
  for(const [button,dir] of [['#prevRoom',-1],['#nextRoom',1]]){
    $(button).onclick=()=>{
      const i=stations.findIndex(el=>el.dataset.scene===active);
      load(stations[(i+dir+stations.length)%stations.length].dataset.scene);
    };
  }
  $('#home').onclick=()=>{
    reset();
    if(sources[0]==='seam'){ yaw=180; pitch=0; zoom=1.8; x=.65; }
    render();
  };
  $('#rotate').onclick=()=>rotate(!rotating);
  $('#in').onclick=()=>magnify(1.2);
  $('#out').onclick=()=>magnify(1/1.2);
  function fullIcon(){
    const on=document.fullscreenElement || viewer.classList.contains('full');
    $('#expandView use').setAttribute('href',on?'#shrink':'#expand');
    $('#expandView').title=on?'Exit full screen':'Full screen';
    $('#expandView').setAttribute('aria-label',$('#expandView').title);
  }
  $('#expandView').onclick=async()=>{
    if (document.fullscreenElement) return document.exitFullscreen();
    if (!viewer.classList.contains('full') && viewer.requestFullscreen){
      try { await viewer.requestFullscreen(); return; } catch { /* CSS fallback */ }
    }
    viewer.classList.toggle('full');
    fullIcon();
  };
  document.addEventListener('fullscreenchange',fullIcon);
  document.addEventListener('keydown',e=>{
    if (e.key==='Escape'){ viewer.classList.remove('full'); fullIcon(); }
  });
  document.querySelectorAll('[data-scene]').forEach(el=>el.onclick=()=>load(el.dataset.scene));
  document.querySelectorAll('.modes button').forEach(el=>el.onclick=()=>{
    rotate(false);
    viewer.dataset.mode=el.dataset.mode;
    if(el.dataset.mode==='lens') lens.focus({preventScroll:true});
    document.querySelectorAll('.modes button').forEach(btn=>btn.setAttribute('aria-pressed',btn===el));
    x=y=.5;
    updateLabels();
    render();
  });
  $('#compare').onchange=()=>load(active);
  canvas.addEventListener('webglcontextlost',e=>{e.preventDefault();useFlat();load(active)});
  canvas.addEventListener('webglcontextrestored',()=>{setup();load(active)});
  document.addEventListener('visibilitychange',schedule);
  setup(); reset(); load(active);
  new ResizeObserver(()=>render()).observe(stage);
  new IntersectionObserver(([entry])=>{visible=entry.isIntersecting;schedule()}).observe(stage);
})();
