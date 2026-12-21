const metrics=[
  [
    ['Raw Poisson','15.61','0.568','0.306'],
    ['Difix-Ref','17.59','0.630','0.259'],
    ['FLUX.2 Init.','17.99','0.639','0.238'],
    ['FLUX.2 Cond.','18.33','0.668','0.205'],
    ['PanoFix','20.13','0.690','0.143']
  ],[
    ['Raw Poisson','18.61','0.716','0.258'],
    ['Difix-Ref','20.33','0.701','0.206'],
    ['FLUX.2 Init.','20.35','0.755','0.259'],
    ['FLUX.2 Cond.','21.19','0.734','0.177'],
    ['PanoFix','22.65','0.803','0.133']
  ],[
    ['Raw 3DGS','22.32','0.778','0.224'],
    ['PanoFix (3DGS)','23.30','0.821','0.134'],
    ['Raw Poisson','23.62','0.860','0.120'],
    ['PanoFix (Poisson)','26.11','0.881','0.084']
  ]
];
const findings=[
  'On real panoramas, PanoFix improves PSNR by 4.52 dB and reduces LPIPS by 53.3% over raw Poisson rendering.',
  'On synthetic panoramas, PanoFix gains 4.04 dB in PSNR over raw Poisson rendering.',
  'Across 3,950 novel views in 50 scenes, PanoFix gains 2.49 dB on Poisson renders and 0.98 dB on 3DGS renders.'
];
const tabs=document.querySelectorAll('.tabs button');
function results(index){
  tabs.forEach((el,i)=>el.setAttribute('aria-pressed',index===i));
  const table=document.querySelector('tbody');
  table.replaceChildren();
  metrics[index].forEach(row=>{
    const tr=table.insertRow();
    if(row[0].startsWith('PanoFix')) tr.className='ours';
    row.forEach(value=>tr.insertCell().textContent=value);
  });
  document.querySelector('#finding').textContent=findings[index];
}
tabs.forEach((el,i)=>el.onclick=()=>results(i));
results(0);
document.querySelector('#copyText').onclick=async function(){
  const code=document.querySelector('code'),status=this.querySelector('span');
  try{
    await navigator.clipboard.writeText(code.textContent);
    status.textContent='Copied';
  } catch {
    const range=document.createRange();
    range.selectNodeContents(code);
    getSelection().removeAllRanges();
    getSelection().addRange(range);
    status.textContent=document.execCommand('copy')?'Copied':'Text selected';
  }
  setTimeout(()=>status.textContent='Copy BibTeX',2000);
};

// The method carousel only uses restored panoramas, independently of the comparison.
(() => {
  const sphere=document.querySelector('#sphere'),still=document.querySelector('#sphereFallback');
  const orbit=document.querySelector('#orbit'),caption=document.querySelector('#modelName');
  const reduced=matchMedia('(prefers-reduced-motion: reduce)');
  const slides=['01519_21','02524_04','01519_34','01012_27','01519_29'].map(id=>{
    const room=document.querySelector('[data-scene="'+id+'"]');
    return {name:room.querySelector('span').textContent,angle:Number(room.dataset.yaw)*Math.PI/180,
      src:'assets/synthetic/'+id+'-restored.webp'};
  });
  const dots=slides.map(({name},i)=>{
    const dot=document.createElement('button');
    dot.setAttribute('aria-label','Show '+name.toLowerCase());
    dot.title=name;
    dot.onclick=()=>select(i);
    document.querySelector('#resultDots').append(dot);
    return dot;
  });
  let index=-1,pending=0,request=0,timer,visible=false,spin=!reduced.matches;
  let angle=0,previousAngle=0,clock=0,frame=0,dragging;
  let gl=location.protocol==='file:'?null:sphere.getContext('webgl',{alpha:true,antialias:true});
  let draw,swap,ready=false,offset=0;
  function fallback(){
    gl=null;sphere.hidden=true;still.hidden=false;
    if(index>=0)still.src=slides[index].src;
  }
  function init(){
    const prog=gl.createProgram();
    function shader(type,source){
      const sh=gl.createShader(type);
      gl.shaderSource(sh,source);
      gl.compileShader(sh);
      if(!gl.getShaderParameter(sh,gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(sh));
      gl.attachShader(prog,sh);
    }
    shader(gl.VERTEX_SHADER,'attribute vec2 p;void main(){gl_Position=vec4(p,0.,1.);}');
    shader(gl.FRAGMENT_SHADER,`
      precision highp float;
      uniform vec2 size;
      uniform sampler2D oldImage,newImage;
      uniform float yaw,previousYaw,progress;
      void main(){
        vec2 uv=(gl_FragCoord.xy-.5*size)/size.y;
        vec2 p=(uv-vec2(0.,.037))/.385;
        float r=length(p);
        if (r>1.) {gl_FragColor=vec4(0.);return;}
        float z=sqrt(max(0.,1.-r*r));
        vec3 n=vec3(p.x,p.y*.98877-z*.14944,p.y*.14944+z*.98877);
        vec2 tex=vec2(fract(.5+(atan(n.x,n.z)+yaw)/6.2831853),.5-asin(clamp(n.y,-1.,1.))/3.1415927);
        vec2 oldTex=vec2(fract(tex.x+(previousYaw-yaw)/6.2831853),tex.y);
        vec3 color=mix(texture2D(oldImage,oldTex).rgb,texture2D(newImage,tex).rgb,smoothstep(0.,1.,progress));
        color*=.66+.34*pow(z,.52);
        color+=.22*pow(1.-z,3.);
        float alpha=smoothstep(0.,1.,(1.-r)*size.y*.385);
        gl_FragColor=vec4(color*alpha,alpha);
      }`);
    gl.linkProgram(prog);
    if(!gl.getProgramParameter(prog,gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(prog));
    gl.useProgram(prog);
    const attr=gl.getAttribLocation(prog,'p');
    gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER,new Float32Array([-1,-1,3,-1,-1,3]),gl.STATIC_DRAW);
    gl.enableVertexAttribArray(attr);gl.vertexAttribPointer(attr,2,gl.FLOAT,false,0,0);
    const u=Object.fromEntries(['yaw','previousYaw','size','progress','oldImage','newImage'].map(k=>[k,gl.getUniformLocation(prog,k)]));
    const textures=[gl.createTexture(),gl.createTexture()];
    let current=0;
    function upload(img,i){
      gl.activeTexture(gl.TEXTURE0+i);
      gl.bindTexture(gl.TEXTURE_2D,textures[i]);
      gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.REPEAT);
      gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
      gl.texImage2D(gl.TEXTURE_2D,0,gl.RGB,gl.RGB,gl.UNSIGNED_BYTE,img);
    }
    swap=img=>{
      if(!ready) upload(img,current);
      gl.uniform1i(u.oldImage,current);
      current=1-current;
      upload(img,current);gl.uniform1i(u.newImage,current);
      offset=ready&&!reduced.matches?performance.now():-1000;
      ready=true;
    };
    draw=t=>{
      const w=sphere.width,h=sphere.height;
      gl.viewport(0,0,w,h);gl.uniform2f(u.size,w,h);gl.uniform1f(u.yaw,angle);
      gl.uniform1f(u.previousYaw,previousAngle);
      gl.uniform1f(u.progress,Math.min(1,Math.max(0,(t-offset)/700)));
      gl.drawArrays(gl.TRIANGLES,0,3);
    };
  }
  function tick(t){
    cancelAnimationFrame(frame);
    if(!visible||document.hidden||!gl||!ready)return;
    if(spin){
      const delta=Math.min(45,Math.max(0,t-clock))*.00014;
      angle+=delta;previousAngle+=delta;
    }
    clock=t;draw(t);
    if(spin||t-offset<700)frame=requestAnimationFrame(tick);
  }
  function schedule(){
    clearTimeout(timer);
    if(visible&&!document.hidden&&spin&&index>=0){
      timer=setTimeout(()=>select(index+1),3600);
    }
  }
  function play(on){
    spin=on;
    orbit.setAttribute('aria-label',spin?'Pause slideshow':'Play slideshow');
    orbit.querySelector('use').setAttribute('href',spin?'#pause':'#play');
    caption.setAttribute('aria-live',spin?'off':'polite');
    schedule();tick(performance.now());
  }
  async function select(i,attempt=0){
    clearTimeout(timer);
    pending=(i+slides.length)%slides.length;
    const id=++request,slide=slides[pending];
    const img=new Image();
    img.src=slide.src;
    try{await img.decode()}catch{
      if(id!==request)return;
      if(attempt+1<slides.length)return select(pending+1,attempt+1);
      caption.textContent='Panoramas unavailable';
      return;
    }
    if(id!==request)return;
    index=pending;
    previousAngle=angle;
    angle=slide.angle-(spin ? .32 : 0);
    caption.textContent='PanoFix · '+slide.name;
    still.alt='PanoFix restoration of the '+slide.name.toLowerCase();
    sphere.setAttribute('aria-label',still.alt);
    dots.forEach((dot,j)=>dot.setAttribute('aria-pressed',j===index));
    if(gl){
      try{swap(img)}catch{fallback()}
    }else still.src=img.src;
    tick(performance.now());schedule();
  }
  function sync(){
    if(visible&&!document.hidden&&index<0)select(0);
    schedule();tick(performance.now());
  }
  if(gl){try{init()}catch{fallback()}}else fallback();
  sphere.addEventListener('webglcontextlost',fallback);
  document.querySelector('#resultPrev').onclick=()=>select(pending-1);
  document.querySelector('#resultNext').onclick=()=>select(pending+1);
  orbit.onclick=()=>play(!spin);
  reduced.addEventListener('change',()=>play(!reduced.matches));
  play(spin);
  sphere.onpointerdown=e=>{play(false);dragging=e;sphere.setPointerCapture(e.pointerId)};
  sphere.onpointermove=e=>{
    if(!dragging)return;
    angle-=(e.clientX-dragging.clientX)*4/sphere.clientWidth;
    dragging=e;tick(performance.now());
  };
  sphere.onlostpointercapture=()=>{dragging=null};
  new ResizeObserver(()=>{
    const d=Math.min(2,devicePixelRatio);
    sphere.width=sphere.clientWidth*d;sphere.height=sphere.clientHeight*d;
    tick(performance.now());
  }).observe(sphere);
  new IntersectionObserver(([e])=>{
    visible=e.isIntersecting;sync();
  }).observe(document.querySelector('.restorations'));
  document.addEventListener('visibilitychange',sync);
})();
