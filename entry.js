const entry=document.querySelector('#entry');
const canvas=document.querySelector('#entryView');
const toggle=document.querySelector('#spinToggle');
const buttons=[...document.querySelectorAll('.orbitLayers button')];
const reduced=matchMedia('(prefers-reduced-motion: reduce)');
const compact=matchMedia('(max-width: 760px)').matches;
const stages=['poisson','panofix','gs','transition'];
const seconds=2.4;
let view,loaded=false,visible=false,spinning=!reduced.matches;
let frame,last,time=0,phase=0,active=-1;

// Hold each stage, then sweep across all twelve views in one continuous wave.
function draw(){
  const step=Math.floor(phase/seconds)%3;
  const blend=Math.max(0,Math.min(1,(phase-step*seconds-1.18)/(seconds-1.18)));
  const stage=(step+Number(blend>=.5))%3;
  if(active!==stage){
    buttons.forEach((button,i)=>button.setAttribute('aria-pressed',i===stage));
    active=stage;
  }
  view?.render(loaded?step:0,loaded?blend:0,time);
}
function rotate(now){
  if(last!==undefined){
    const dt=Math.min(now-last,120)/1000;
    time+=dt;
    phase=(phase+dt)%(3*seconds);
  }
  last=now;
  draw();
  frame=requestAnimationFrame(rotate);
}
function sync(){
  cancelAnimationFrame(frame);
  last=undefined;
  toggle.setAttribute('aria-label',spinning?'Pause animation':'Resume animation');
  toggle.querySelector('use').setAttribute('href',spinning?'#pause':'#play');
  if(!view||!visible||document.hidden)return;
  view.resize();
  draw();
  if(loaded&&spinning)frame=requestAnimationFrame(rotate);
}
toggle.onclick=()=>{spinning=!spinning;sync()};
for(const button of buttons)button.onclick=()=>{
  phase=Number(button.dataset.step)*seconds;
  draw();
};
document.querySelector('footer a[href="#overview"]').onclick=()=>{time=phase=0;sync()};
reduced.addEventListener('change',()=>{spinning=!reduced.matches;sync()});
document.addEventListener('visibilitychange',sync);
let started=false;
new IntersectionObserver(entries=>{
  visible=entries.at(-1).isIntersecting;
  if(visible&&!started){
    started=true;
    init().catch(()=>{
      spinning=false;sync();
      toggle.disabled=true;
      buttons.forEach(button=>button.disabled=true);
    });
  }
  sync();
}).observe(entry);
new ResizeObserver(sync).observe(entry);

// A full 360° x 180° frame always occupies one 2:1 tile.
function layout(){
  const width=entry.clientWidth,height=entry.clientHeight;
  const margin=height<500?54:72;
  const available=Math.max(1,height-2*margin);
  const ratio=width/available;
  const cols=ratio<1.03?2:width/height<1.44?3:ratio<4.4?4:6;
  const rows=12/cols;
  const cw=Math.min(width/cols,2*available/rows);
  const scale=Math.min(devicePixelRatio,2,Math.sqrt(4400000/(6*cw*cw)));
  const tile=Math.max(2,rows%2?2*Math.round(cw*scale/2):Math.round(cw*scale));
  canvas.style.width=cw*cols+'px';
  canvas.style.height=cw*rows/2+'px';
  entry.style.setProperty('--bar',((height-cw*rows/2)/2)+'px');
  return {w:tile*cols,h:tile/2*rows,cols,rows,gap:Math.max(1,Math.round(2*scale))};
}

// Each atlas stores twelve complete panoramas in four columns and three rows.
async function wall(images){
  const T=await import('./vendor/three.module.min.js');
  if(!canvas.getContext('webgl2',{alpha:false,antialias:false}))throw Error('WebGL unavailable');
  const renderer=new T.WebGLRenderer({canvas,alpha:false,antialias:false});
  const makeTexture=image=>{
    const texture=new T.Texture(image);
    texture.flipY=false;
    texture.needsUpdate=true;
    return texture;
  };
  const textures=[makeTexture(images[0])];
  const uniforms={before:{value:textures[0]},after:{value:textures[0]},
    centers:{value:textures[0]},reveal:{value:false},
    size:{value:new T.Vector2()},grid:{value:new T.Vector2()},gap:{value:1},
    progress:{value:0},elapsed:{value:0}};
  const scene=new T.Scene(),camera=new T.Camera();
  const material=new T.ShaderMaterial({
    uniforms,depthTest:false,depthWrite:false,
    vertexShader:'void main(){gl_Position=vec4(position.xy,0.,1.);}',
    fragmentShader:`
      precision highp float;
      uniform vec2 size,grid;
      uniform float gap,progress,elapsed;
      uniform sampler2D before,after,centers;
      uniform bool reveal;
      void main(){
        vec2 screen=vec2(gl_FragCoord.x/size.x,1.-gl_FragCoord.y/size.y);
        vec2 tile=floor(screen*grid);
        vec2 local=fract(screen*grid);
        vec2 cell=size/grid;
        float id=tile.y*grid.x+tile.x;
        vec2 packedCell=vec2(mod(id,4.),floor(id/4.));
        vec2 packSize=vec2(4.,3.);
        // Wrap within this panorama. Use continuous gradients across its moving seam.
        vec2 pos=vec2(fract(local.x+elapsed/24.),local.y);
        vec2 dx=vec2(1./cell.x,0.)/packSize;
        vec2 dy=vec2(0.,-1./cell.y)/packSize;
        vec2 edge=.5/cell;
        vec2 uv=(packedCell+clamp(pos,edge,1.-edge))/packSize;
        float wave=dot(screen,vec2(.84,.16));
        vec3 a=textureGrad(before,uv,dx,dy).rgb;
        vec3 b=textureGrad(after,uv,dx,dy).rgb;
        vec3 color;
        if(reveal){
          // The narrow-radius pass uses the same fitted Gaussians and camera.
          float front=1.49*progress-wave;
          vec3 dots=textureGrad(centers,uv,dx,dy).rgb;
          color=mix(a,dots,.82*smoothstep(0.,.23,front));
          color=mix(color,b,smoothstep(.24,.49,front));
        }else{
          color=mix(a,b,smoothstep(0.,.34,1.34*progress-wave));
        }
        vec2 dist=min(local,1.-local)*cell;
        float line=smoothstep(.5*gap-.5,.5*gap+.5,min(dist.x,dist.y));
        color=mix(vec3(.038,.054,.088),color,line);
        gl_FragColor=vec4(color,1.);
      }`
  });
  const mesh=new T.Mesh(new T.PlaneGeometry(2,2),material);
  mesh.frustumCulled=false;
  scene.add(mesh);
  return {
    complete(){
      for(let i=1;i<images.length;i++){
        textures[i]=makeTexture(images[i]);
        renderer.initTexture(textures[i]);
      }
      uniforms.centers.value=textures[3];
    },
    resize(){
      const {w,h,cols,rows,gap}=layout();
      if(w!==canvas.width||h!==canvas.height)renderer.setSize(w,h,false);
      uniforms.size.value.set(w,h);uniforms.grid.value.set(cols,rows);uniforms.gap.value=gap;
    },
    render(step,blend,t){
      uniforms.before.value=textures[step]||textures[0];
      uniforms.after.value=textures[(step+1)%3]||textures[0];
      uniforms.reveal.value=step===1&&blend>0;
      uniforms.progress.value=blend;uniforms.elapsed.value=t%24;
      renderer.render(scene,camera);
    }
  };
}

// Keep every view and the stage controls available without WebGL.
function flat(images){
  const ctx=canvas.getContext('2d',{alpha:false});
  let dims;
  return {
    resize(){
      dims=layout();canvas.width=dims.w;canvas.height=dims.h;
      ctx.imageSmoothingQuality='high';
    },
    render(step,blend,t){
      const {w,h,cols,rows,gap}=dims;
      const cw=w/cols,ch=h/rows,offset=Math.round((t%24)/24*cw);
      ctx.fillStyle='#0a0e16';ctx.fillRect(0,0,w,h);
      for(let i=0;i<12;i++){
        const x=i%cols,y=Math.floor(i/cols);
        const paint=img=>{
          const sw=img.naturalWidth/4,sh=img.naturalHeight/3;
          const sx=i%4*sw,sy=Math.floor(i/4)*sh;
          const cut=sw*offset/cw;
          if(offset<cw)ctx.drawImage(img,sx+cut,sy,sw-cut,sh,x*cw,y*ch,cw-offset,ch);
          if(offset)ctx.drawImage(img,sx,sy,cut,sh,x*cw+cw-offset,y*ch,offset,ch);
        };
        paint(images[step]||images[0]);
        if(blend&&loaded){
          const delay=.45*(x+.5)/cols+.1*(y+.5)/rows;
          ctx.globalAlpha=Math.min(1,Math.max(0,(blend-delay)/.45));
          paint(images[(step+1)%3]);ctx.globalAlpha=1;
        }
        ctx.fillRect(x*cw,y*ch,cw,gap);
        ctx.fillRect(x*cw,y*ch,gap,ch);
      }
    }
  };
}
async function load(stage,small=compact){
  const img=new Image();
  img.src='assets/wall/'+stage+(small?'-sm':'')+'.webp?v=erp3';
  try{await img.decode();return img}
  catch(error){if(!small)return load(stage,true);throw error}
}
async function init(){
  const images=[await load(stages[0])];
  const rest=Promise.all(stages.slice(1).map(stage=>load(stage).catch(()=>null)));
  try{view=await wall(images)}catch{view=flat(images)}
  sync();
  images.push(...await rest);
  if(!images[1]||!images[2])throw Error("Missing panorama atlas");
  images[3]??=images[2];
  view.complete?.();
  loaded=true;sync();
}
