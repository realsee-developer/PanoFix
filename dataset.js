const dialog=document.querySelector('#sampleDialog');
const stage=document.querySelector('#sampleStage');
const flat=stage.querySelector('img');
const message=stage.querySelector('[role=status]');
const layers=dialog.querySelector('[role=group]');
const scenes=[
  {id:'01012',target:20,angle:[2.34,.51]},
  {id:'01519',target:34,angle:[-2.38,.51]},
  {id:'02524',target:16,angle:[-2.18,.51]}
];
const choices=document.querySelectorAll('#triplets .sampleTop button');
const grid=document.querySelector('#triplets .sampleGrid');
const status=document.querySelector('#houseStatus');
const idText=n=>String(n).padStart(2,'0');
let pick=0,selected,metadata,house,serial=0;
function triplet(){
  const [target,ref]=metadata.pairs[pick];
  const base=selected.base;
  return [
    {title:'Poisson render',description:'Input · Target view '+idText(target),src:base+idText(target)+'-raw.webp'},
    {title:'Reference',description:'Input · Nearby view '+idText(ref),src:base+idText(ref)+'.webp'},
    {title:'Ground truth',description:'Supervision · Target view '+idText(target),src:base+idText(target)+'.webp'}
  ];
}
function choosePair(index){
  if(!metadata)return;
  const count=metadata.pairs.length;
  pick=(index+count)%count;
  const [target]=metadata.pairs[pick];
  const images=triplet();
  document.querySelector('#pairNumber').textContent=(pick+1)+' / '+count;
  house?.highlight(target);
  grid.replaceChildren(...images.map((image,i)=>{
    const button=document.createElement('button');
    button.setAttribute('aria-haspopup','dialog');
    button.innerHTML=`<span class="samplePhoto"><img width="800" height="400" alt=""><svg aria-hidden="true"><use href="#expand"/></svg></span>
      <b>${image.title}</b><small>${image.description}</small>`;
    button.querySelector('img').src=image.src;
    button.onclick=()=>openSample('Scene '+selected.id+' · View '+idText(target),images,i);
    return button;
  }));
  grid.scrollLeft=0;
}
function openCamera(i){
  if(!metadata)return;
  const pair=metadata.pairs.findIndex(p=>p[0]===i);
  const name='Scene '+selected.id+' · View '+idText(i);
  if(pair<0)return;
  choosePair(pair);
  openSample(name,triplet(),2);
}
async function select(index){
  const token=++serial;
  selected=scenes[index];
  selected.base='assets/houses/'+selected.id+'/';
  metadata=null;
  const base=selected.base;
  choices.forEach((b,i)=>b.setAttribute('aria-pressed',i===index));
  document.querySelector('#houseCount').textContent='';
  status.textContent='Loading scene…';
  status.hidden=false;
  grid.replaceChildren();
  try{
    const info=await fetch(base+'scene.json').then(r=>r.json());
    if(token!==serial)return;
    metadata=info;
    info.angle=selected.angle;
    choosePair(info.pairs.findIndex(p=>p[0]===selected.target));
    document.querySelector('#houseCount').textContent='3 of '+info.points.length+' viewpoints';
    if(!house&&!document.querySelector('#houseCanvas').getContext('webgl2',{alpha:true,antialias:true}))throw Error('WebGL unavailable');
    house=await import('./house.js?v=4');
    if(token!==serial)return;
    await house.displayHouse(info,base,openCamera);
    if(token!==serial)return;
    house.highlight(info.pairs[pick][0]);
    status.hidden=true;
  }catch(e){
    if(token!==serial)return;
    status.textContent='The 3D view is unavailable. Explore the panoramas below.';
    console.warn(e);
  }
}
choices.forEach((b,i)=>b.onclick=()=>select(i));
document.querySelector('#prevPair').onclick=()=>choosePair(pick-1);
document.querySelector('#nextPair').onclick=()=>choosePair(pick+1);
const observer=new IntersectionObserver(entries=>{
  if(!entries.at(-1).isIntersecting)return;
  observer.disconnect();
  if(!serial)select(1);
},{rootMargin:'300px'});
observer.observe(document.querySelector('#houseStage'));

// Keep the entire equirectangular frame visible for every layer.
let loadId=0;
function openSample(name,images,index){
  document.querySelector('#sampleTitle').textContent=name+' · 360°';
  layers.replaceChildren(...images.map((image,i)=>{
    const button=document.createElement('button');
    button.textContent=image.title;
    button.onclick=()=>selectLayer(images,i);
    return button;
  }));
  dialog.showModal();
  selectLayer(images,index);
}
async function selectLayer(images,index){
  const id=++loadId;
  const image=images[index];
  [...layers.children].forEach((b,i)=>b.setAttribute('aria-pressed',i===index));
  message.hidden=false;
  message.textContent='Loading…';
  flat.hidden=true;
  flat.alt=image.title+' · '+image.description+' · 360° panorama';
  flat.src=image.src;
  try{
    await flat.decode();
    if(id!==loadId)return;
    flat.hidden=false;
    message.hidden=true;
  }catch{
    if(id===loadId)message.textContent='Panorama unavailable';
  }
}
document.querySelector('#closeSample').onclick=()=>dialog.close();
dialog.onclick=e=>{if(e.target===dialog)dialog.close()};
dialog.onclose=()=>{loadId++};
