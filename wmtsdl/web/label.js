(()=>{
'use strict';
const types={gain:['新增','#d73922'],loss:['消亡','#1476dc'],unchanged:['无变化','#08775e'],ignore:['不确定','#826219']};
const dlg=document.createElement('dialog');
dlg.id='labelDialog';dlg.setAttribute('aria-label','建筑变化标注');
dlg.innerHTML=`<header><strong>手动标注</strong><select id="labScene" aria-label="标注视野"></select>
<button id="labFolder">打开样本目录</button><span class="labFill"></span><span id="labCount"></span>
<button id="labSave">保存样本</button><button id="labClose">关闭</button></header>
<nav>${Object.entries(types).map(([k,[name,color]],i)=>`<button data-kind="${k}" style="--ink:${color}">${i+1}　${name}</button>`).join('')}
<button id="labFinish">右键完成</button><button id="labUndo">撤销</button><button id="labDelete">删除选中</button><span class="labFill"></span>
<button id="labView" title="切换双屏、仅 A 或仅 B">双屏</button><button id="labMinus">−</button><span id="labZoom"></span><button id="labPlus">＋</button><button id="labFit">适应窗口</button></nav>
<div id="labAuto"><select id="labEngine" aria-label="识别方式"><option value="instance">AI 实例分割</option><option value="classic">2.9 规则</option></select><label><input type="checkbox" checked id="labShow"> 自动识别</label>
<input id="labAlpha" aria-label="自动识别不透明度" type="range" min="0" max="100" step="5" value="30">
<span id="labAlphaValue">30%</span><label><input type="checkbox" id="labEdges"> 仅看轮廓</label><span id="labResult" role="status"></span><span class="labFill"></span>
<span>左键加点 · 右键闭合</span></div>
<div id="labInstances" hidden><select id="labPick" aria-label="建筑实例"></select>
<button id="labAdopt">采用轮廓</button><button id="labExport">导出实例 GeoJSON</button>
<span id="labHint">按住 Alt 点击图斑定位，采用后可拖动顶点，右键确认。</span></div>
<div id="labBoard"><section><div id="labA">A</div><canvas></canvas></section><section><div id="labB">B</div><canvas></canvas></section></div>
<footer><span id="labMsg" role="status"></span><span id="labHelp">滚轮缩放 · 右键拖动平移 · Ctrl+Z 撤销 · Esc 取消 · Ctrl+S 保存</span></footer>`;
document.body.append(dlg);
const panes=[...dlg.querySelectorAll('canvas')], kinds=[...dlg.querySelectorAll('[data-kind]')];
let scene=null,images=[],boxes=[],undo=[],saved='[]',choice='gain',selected=-1,drag=null,busy=false;
let historyRows=[],loading=null;
let factor=1,cx=0,cy=0,mode=0,active='',rootPath='',savedCount=0;
let candidates=[],focusIndex=-1;
let points=[],hover=null,overlay=null,edges=null,prediction=null;
const dirty=()=>points.length>0||JSON.stringify(boxes)!==saved;
const msg=(s,bad=false)=>{$('labMsg').textContent=s;$('labMsg').classList.toggle('bad',bad)};
const api=async data=>{const ans=await post('/api/samples',data);if(ans.error)throw Error(ans.error);return ans};
const date=t=>String(t||'日期未标注').replace(/^(\d{4})(\d{2})(\d{2})0{6}$/,'$1-$2-$3');
const clamp=(v,lo,hi)=>Math.max(lo,Math.min(hi,v));
const equal=(a,b)=>a[0]===b[0]&&a[1]===b[1];
const turn=(a,b,c)=>(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]);
function intersects(a,b,c,d){
 for(const k of [0,1])if(Math.max(a[k],b[k])<Math.min(c[k],d[k])||Math.max(c[k],d[k])<Math.min(a[k],b[k]))return false;
 return turn(a,b,c)*turn(a,b,d)<=0&&turn(c,d,a)*turn(c,d,b)<=0;
}
function inside(p,poly){
 let hit=false;
 for(let j=poly.length-1,i=0;i<poly.length;j=i++){
  const [x,y]=poly[i],[u,v]=poly[j];
  if((y>p[1])!==(v>p[1])&&p[0]<(u-x)*(p[1]-y)/(v-y)+x)hit=!hit;
 }
 return hit;
}
function polygonOf(box){
 if(box.polygon)return box.polygon;
 const [x,y,r,b]=box.xyxy;return [[x,y],[r,y],[r,b],[x,b]];
}
function outlineLayer(img){
 const layer=document.createElement('canvas'),w=layer.width=img.width,h=layer.height=img.height;
 const c=layer.getContext('2d');c.drawImage(img,0,0);
 const frame=c.getImageData(0,0,w,h),a=frame.data;
 const src=new Uint32Array(a.buffer).slice();
 for(let y=1;y<h-1;y++)for(let x=1;x<w-1;x++){
  const i=y*w+x,v=src[i];
  if(v===src[i-1]&&v===src[i+1]&&v===src[i-w]&&v===src[i+w])a[4*i+3]=0;
 }
 c.putImageData(frame,0,0);
 return layer;
}
function focusInstance(index){
 focusIndex=index;
 $('labPick').value=String(index);
 $('labAdopt').disabled=index<0;
 const item=candidates[index];
 if(!item)return fit();
 const xs=item.polygon.map(p=>p[0]),ys=item.polygon.map(p=>p[1]);
 const w=Math.max(...xs)-Math.min(...xs),h=Math.max(...ys)-Math.min(...ys);
 cx=(Math.min(...xs)+Math.max(...xs))/2;cy=(Math.min(...ys)+Math.max(...ys))/2;
 factor=clamp(.68*Math.min(images[0].width/(w+32),images[0].height/(h+32)),1,14);
 $('labShow').checked=true;paint();
}
$('labPick').onchange=()=>focusInstance(+$('labPick').value);
$('labAdopt').onclick=()=>{
 if(busy||drag||!candidates[focusIndex])return;
 if(points.length)return msg('请先完成当前轮廓，或按 Esc 取消。',true);
 const item=candidates[focusIndex];
 choice=item.tag===1?'gain':'loss';selected=-1;hover=null;
 points=item.polygon.map(p=>p.slice());ui();paint();
 msg('拖动白色顶点调整轮廓，右键确认，Esc 放弃。确认后点“保存样本”。');
};
$('labExport').onclick=()=>{
 if(!scene||!candidates.length||busy)return;
 const m=scene.meta;
 function coord([x,y]){
  if(m.grid==='geographic')return [m.west+x*m.step,m.north-y*m.step];
  const n=256*2**m.zoom;
  return [360*(m.x+x)/n-180,180/Math.PI*Math.atan(Math.sinh(Math.PI*(1-2*(m.y+y)/n)))];
 }
 const features=candidates.map(o=>{
   let ring=o.polygon.map(coord);
   if(ring.some(p=>!p.every(Number.isFinite)))throw Error('无效的影像坐标');
   const area=ring.reduce((z,[x,y],i)=>z+x*ring[(i+1)%ring.length][1]-y*ring[(i+1)%ring.length][0],0);
   if(area<0)ring.reverse();ring.push(ring[0]);
   return {type:'Feature',id:o.id,properties:{change:o.tag===1?'gain':'loss',pixels:o.area,early:m.A.time,late:m.B.time},
     geometry:{type:'Polygon',coordinates:[ring]}};
 });
 const url=URL.createObjectURL(new Blob([JSON.stringify({type:'FeatureCollection',features})],{type:'application/geo+json'}));
 const a=document.createElement('a');a.href=url;a.download='MapForge_建筑变化实例_'+Date.now()+'.geojson';a.click();
 setTimeout(()=>URL.revokeObjectURL(url),5000);msg('已导出 '+features.length+' 个自动候选，不含手绘修改。');
};
$('labEngine').onchange=()=>{
 $('roofEngine').value=$('labEngine').value;
 resetDetection();requestDraw();
 if(scene&&!busy)detect();
};
function clearOverlay(){
 candidates=[];focusIndex=-1;$('labInstances').hidden=true;

 prediction?.abort();prediction=null;
 overlay?.close();overlay=null;edges=null;
 $('labResult').textContent='';
}
async function detect(){
 clearOverlay();paint();
 const run=new AbortController();prediction=run;
 const status=$('labResult');
 status.textContent='识别中，可继续标注';
 try{
  const pair=document.createElement('canvas'),c=pair.getContext('2d');
  pair.width=images[0].width;pair.height=2*images[0].height;
  images.forEach((im,j)=>c.drawImage(im,0,j*im.height));
  const body=await new Promise(resolve=>pair.toBlob(resolve,'image/png'));
  if(run.signal.aborted)return;
  if(!body)throw Error('影像编码失败');
  // Request an opaque mask so opacity is applied exactly once on both panes.
  const params=new URLSearchParams({...detectionSettings(),opaque:'1',details:'1'});
  const res=await fetch('/api/change?'+params,{method:'POST',headers:{'Content-Type':'image/png','X-Token':TOKEN},body,signal:run.signal});
  if(!res.ok)throw Error((await res.json()).error||'识别失败');
  const ai=params.get('engine')==='instance';
  const data=ai?await res.json():null;
  if(run.signal.aborted)return;
  const blob=data?new Blob([Uint8Array.from(atob(data.image),s=>s.charCodeAt(0))],{type:'image/png'}):await res.blob();
  const img=await createImageBitmap(blob);
  if(run.signal.aborted){img.close();return}
  overlay=img;
  const counts=data?.objects||JSON.parse(res.headers.get('X-Change-Stats')||'{}');
  if(data?.instances.length){
    candidates=data.instances;
    $('labPick').replaceChildren(new Option('全部实例 · '+candidates.length,-1),...candidates.map((o,i)=>new Option('#'+o.id+'　'+(o.tag===1?'新增':'消亡')+'　'+o.area+' px',i)));
    $('labAdopt').disabled=true;$('labInstances').hidden=false;
    $('labHint').textContent=candidates.length<counts.roof_gain+counts.roof_loss?'可导出 '+candidates.length+' 个外轮廓，超限或过于复杂的实例仅显示栅格。':'Alt + 单击定位实例 · 采用后可拖动顶点，右键确认';
  }
  status.textContent='红色新增 '+(counts.roof_gain||0)+'　蓝色消亡 '+(counts.roof_loss||0)+' · '+(data?.elapsed??res.headers.get('X-Elapsed'))+' 秒'+(data?.filtered?' · 已过滤 '+data.filtered+' 处':'');
  paint();
 }catch(e){
  if(!run.signal.aborted)status.textContent=(e.message||'识别失败')+'，可继续手绘';
 }
}
$('labShow').onchange=paint;
$('labEdges').onchange=()=>{
 const lines=$('labEdges').checked;
 $('labShow').checked=true;$('labAlpha').disabled=lines;
 $('labAlphaValue').textContent=lines?'线框':$('labAlpha').value+'%';
 paint();
};
$('labAlpha').oninput=()=>{
 $('labAlphaValue').textContent=$('labAlpha').value+'%';$('labShow').checked=true;paint();
};
function ui(){
 $('labSave').disabled=busy||!scene||!dirty()||!boxes.length||!!points.length;
 $('labUndo').disabled=busy||(!undo.length&&!points.length);
 $('labDelete').disabled=busy||selected<0;
 $('labFolder').disabled=busy||!savedCount;
 $('labClose').disabled=busy&&!loading;
 $('labScene').disabled=busy;$('labEngine').disabled=busy;
 $('labCount').textContent='当前 '+boxes.length+' 面'+(dirty()?' · 未保存':'')+'　累计 '+savedCount+' 面';
 $('labFinish').disabled=busy||points.length<3;
 $('labFinish').textContent=points.length?'右键完成 · '+points.length+' 点':'右键完成';
 for(const b of kinds)b.setAttribute('aria-pressed',String(b.dataset.kind===choice));
}
function remember(){
 undo.push(boxes.slice());if(undo.length>100)undo.shift();
}
function choose(kind){
 if(busy)return;
 choice=kind;
 if(selected>=0&&boxes[selected].class!==kind){
  remember();boxes[selected]={...boxes[selected],class:kind};
  msg('已调整第 '+(selected+1)+' 个面的类别');selected=-1;
 }
 ui();paint();
}
for(const b of kinds)b.onclick=()=>choose(b.dataset.kind);
function changed(){
 selected=-1;ui();paint();
 msg(!boxes.length&&scene?.id?'请保留至少一个面，或撤销删除。':'左键沿轮廓逐点勾画，右键闭合。');
}
function cancelDraft(){points=[];hover=null;changed()}
$('labUndo').onclick=()=>{
 if(busy)return;
 if(points.length){points.pop();hover=null;changed()}
 else if(undo.length){boxes=undo.pop();changed()}
};
$('labDelete').onclick=()=>{if(selected>=0&&!busy){remember();boxes.splice(selected,1);changed()}};
function finish(){
 if(busy||!points.length)return;
 if(points.length<3)return msg('至少需要 3 个点，再右键完成。',true);
 let twice=0;
 for(let i=0;i<points.length;i++){
  const a=points[i],b=points[(i+1)%points.length],c=points[(i+points.length-1)%points.length];
  if(turn(c,a,b)===0&&(a[0]-c[0])*(b[0]-a[0])+(a[1]-c[1])*(b[1]-a[1])<0)
   return msg('边线折返，请撤销上一个点。',true);
  twice+=a[0]*b[1]-a[1]*b[0];
  for(let j=i+2;j<points.length;j++){
   if(!i&&j===points.length-1)continue;
   if(intersects(a,b,points[j],points[(j+1)%points.length]))return msg('边线交叉，请撤销调整。',true);
  }
 }
 if(Math.abs(twice)<16)return msg('面积过小，请至少圈出 8 平方像素。',true);
 if(boxes.some(({polygon:p})=>{
  const start=p.findIndex(v=>equal(v,points[0]));
  return start>=0&&p.length===points.length&&[1,-1].some(dir=>points.every((v,i)=>equal(v,p[(start+dir*i+p.length)%p.length])));
 }))return msg('该面已标注，按 Esc 取消本次绘制。',true);
 remember();boxes.push({class:choice,polygon:points});cancelDraft();
}
$('labFinish').onclick=finish;
function addPoint(p,force){
 if(!points.length&&!force){
  selected=boxes.findLastIndex(o=>inside(p,o.polygon));
  if(selected>=0){
   choice=boxes[selected].class;ui();paint();
   return msg('已选中第 '+(selected+1)+' 个面，可改类别或删除。按住 Shift 可在面内起笔。');
  }
 }
 if(points.length>=512)return msg('已到 512 个点，请右键完成。',true);
 if(points.some(q=>equal(p,q)))return msg('该点已存在，右键即可完成。',true);
 selected=-1;points.push(p);hover=null;
 ui();paint();msg('已落 '+points.length+' 点 · 右键闭合 · Ctrl+Z 撤回一点 · Esc 取消');
}
function paint(){
 if(!scene)return;
 const {width:w,height:h}=images[0];
 const first=panes[mode===2?1:0];
 const fit=Math.min(first.clientWidth/w,first.clientHeight/h);
 if(!fit)return;
 const scale=factor*fit;
 $('labZoom').textContent=Math.round(scale*100)+'%';
 const mx=Math.min(w/2,first.clientWidth/scale/2), my=Math.min(h/2,first.clientHeight/scale/2);
 cx=clamp(cx,mx,w-mx);cy=clamp(cy,my,h-my);
 panes.forEach((cv,j)=>{
  if(!cv.clientWidth)return;
  const dpr=Math.min(2,window.devicePixelRatio||1),W=cv.clientWidth,H=cv.clientHeight;
  cv.width=Math.round(W*dpr);cv.height=Math.round(H*dpr);
  const c=cv.getContext('2d'),ox=W/2-cx*scale,oy=H/2-cy*scale;
  cv.pos={scale,ox,oy};
  c.scale(dpr,dpr);c.drawImage(images[j],ox,oy,w*scale,h*scale);
  if(overlay&&$('labShow').checked){
   const lines=$('labEdges').checked;
   if(lines&&!edges)edges=outlineLayer(overlay);
   c.save();c.imageSmoothingEnabled=false;c.globalAlpha=lines?1:Number($('labAlpha').value)/100;
   c.drawImage(lines?edges:overlay,ox,oy,w*scale,h*scale);c.restore();
  }
  const xy=([x,y])=>[ox+x*scale,oy+y*scale];
  function trace(poly,close){
   c.beginPath();c.moveTo(...xy(poly[0]));
   for(const v of poly.slice(1))c.lineTo(...xy(v));
   if(close)c.closePath();
  }
  if(candidates[focusIndex]&&$('labShow').checked&&!points.length){
   c.save();trace(candidates[focusIndex].polygon,true);c.strokeStyle='#073851';c.lineWidth=4;c.stroke();
   c.strokeStyle='#5dffe4';c.lineWidth=2;c.stroke();c.restore();
  }
  for(const [i,box] of boxes.entries()){
   const [title,color]=types[box.class],poly=box.polygon;
   trace(poly,true);
   c.lineWidth=2;c.strokeStyle=color;c.fillStyle=color+'28';c.fill();c.stroke();
   if(i===selected){c.setLineDash([4,3]);c.strokeStyle='white';c.stroke();c.setLineDash([])}
   const [x,y]=xy(poly.reduce((a,b)=>a[1]<b[1]?a:b)),txt=(i+1)+' '+title;
   c.font='12px Microsoft YaHei,sans-serif';
   const ty=y>=18?y-18:y;
   const xs=poly.map(v=>v[0]);
   if(i===selected||(Math.max(...xs)-Math.min(...xs))*scale>=38){
    c.fillStyle=color;c.fillRect(x,ty,c.measureText(txt).width+8,18);c.fillStyle='white';c.fillText(txt,x+4,ty+13)
   }
  }
  if(points.length){
   const color=types[choice][1];
   c.lineWidth=2;c.strokeStyle=color;
   trace(points,false);c.stroke();
   c.setLineDash([5,4]);
   trace(hover?[points.at(-1),hover,points[0]]:[points.at(-1),points[0]],false);c.stroke();c.setLineDash([]);
   for(const [idx,p] of points.entries()){
    c.beginPath();c.arc(...xy(p),idx?3.5:5,0,Math.PI*2);c.fillStyle='white';c.fill();c.stroke();
   }
  }
 });
}
function fit(){if(scene){factor=1;cx=images[0].width/2;cy=images[0].height/2;paint()}}
function zoom(r,p=[cx,cy]){
 if(!scene||drag)return;
 const f=clamp(factor*r,1,16);
 cx=p[0]+(cx-p[0])*factor/f;cy=p[1]+(cy-p[1])*factor/f;factor=f;paint();
}
$('labMinus').onclick=()=>zoom(1/1.4);$('labPlus').onclick=()=>zoom(1.4);$('labFit').onclick=fit;
$('labView').onclick=()=>{
 mode=(mode+1)%3;panes[0].parentElement.hidden=mode===2;panes[1].parentElement.hidden=mode===1;
 $('labView').textContent=['双屏','仅 A','仅 B'][mode];paint();
};
new ResizeObserver(paint).observe($('labBoard'));
for(const cv of panes){
 function point(e,limit=true){
  const {scale,ox,oy}=cv.pos;
  const r=cv.getBoundingClientRect(),x=Math.round((e.clientX-r.left-ox)/scale),y=Math.round((e.clientY-r.top-oy)/scale);
  return limit?[clamp(x,0,images[0].width),clamp(y,0,images[0].height)]:[x,y];
 }
 cv.oncontextmenu=e=>e.preventDefault();
 cv.onwheel=e=>{e.preventDefault();if(scene){hover=null;zoom(e.deltaY<0?1.25:.8,point(e))}};
 cv.onpointerdown=e=>{
  if(!scene||busy||drag||e.button>2)return;
  const p=point(e,false);
  if(!e.button&&(p[0]<0||p[0]>images[0].width||p[1]<0||p[1]>images[0].height))return;
  if(!e.button&&e.altKey&&!points.length&&candidates.length){
   const k=candidates.findIndex(o=>inside(p,o.polygon));
   if(k>=0)focusInstance(k);else msg('此处没有可选择的自动实例。');return;
  }
  cv.setPointerCapture(e.pointerId);
  const vertex=e.button?-1:points.findIndex(q=>Math.hypot(q[0]-p[0],q[1]-p[1])*cv.pos.scale<=7);
  drag={vertex,id:e.pointerId,start:p,button:e.button,x:e.clientX,y:e.clientY,cx,cy,moved:false};
 };
 cv.onpointermove=e=>{
  if(!scene||busy)return;
  if(!drag){if(points.length){hover=point(e);paint()}return}
  if(drag.id!==e.pointerId)return;
  const dx=e.clientX-drag.x,dy=e.clientY-drag.y;
  if(Math.hypot(dx,dy)>4)drag.moved=true;
  if(drag.moved&&drag.vertex>=0){points[drag.vertex]=point(e);hover=null;paint();return}
  if(drag.moved&&drag.button){hover=null;cx=drag.cx-dx/cv.pos.scale;cy=drag.cy-dy/cv.pos.scale;paint()}
 };
 cv.onpointerleave=()=>{if(hover){hover=null;paint()}};
 cv.onpointerup=e=>{
  if(drag?.id!==e.pointerId)return;
  const d=drag;drag=null;
  if(d.moved||busy||d.vertex>=0)return;
  if(d.button===2)finish();
  if(d.button===0)addPoint(d.start,e.shiftKey);
 };
 cv.onpointercancel=cv.onlostpointercapture=e=>{if(drag?.id===e.pointerId){drag=null;paint()}};
}
function previous(meta,w,h){
 return historyRows.find(row=>{
  if(row.w!==w||row.h!==h)return false;
  const m=row.meta;
  if(m.grid!=='WebMercatorXYZ'||m.zoom!==meta.zoom||m.x!==meta.x||m.y!==meta.y)return false;
  return ['A','B'].every(key=>meta[key].time&&meta[key].provider!=='custom'&&
   ['provider','dataset','layer','time'].every(k=>String(meta[key][k]||'')===m[key][k]));
 });
}
async function capture(signal){
 if(!fixed||!S.info)throw Error('请关闭标注，先固定 A，再切换到后期 B。');
 const a={...fixed},b=source(),z=Math.max(2,Math.min(18,Math.round(M.z))),gen=M.gen;
 const cv=$('mapCanvas'),w=cv.width,h=cv.height,n=2**z;
 if(!w||!h||w*h>5000000)throw Error('请缩小地图窗口再标注');
 const x=Math.ceil(lon2px(M.lon,z)-w/2-.5),y=Math.ceil(lat2py(M.lat,z)-h/2-.5);
 const info=s=>({provider:s.provider,dataset:s.dataset,layer:s.layer,time:s.time});
 const meta={A:info(a),B:info(b),x,y,zoom:z};
 const prior=previous(meta,w,h);
 if(prior)return api({action:'load',id:prior.id});
 const output=[0,1].map(()=>{const c=document.createElement('canvas');c.width=w;c.height=h;return c});
 const jobs=[];
 [a,b].forEach((s,i)=>{
  for(let row=Math.max(0,Math.floor(y/256));row<=Math.min(n-1,Math.floor((y+h-1)/256));row++)
   for(let col=Math.max(0,Math.floor(x/256));col<=Math.min(n-1,Math.floor((x+w-1)/256));col++)
    jobs.push({s,i,row,col});
 });
 let missing=0,done=0;
 async function worker(){
  while(jobs.length&&!signal.aborted){
   const {s,i,row,col}=jobs.pop();
   try{
    const cache=(compareMode==='diff'||(!s.overlay&&(i||compareMode)))&&M.tiles.get([gen,i?'b':'a',z,col,row].join('_'))?.img;
    let img=cache;
    if(!img){
     const res=await fetch('/api/maptile',{method:'POST',headers:{'Content-Type':'application/json','X-Token':TOKEN},
      body:JSON.stringify({...s,overlay:0,z,x:col,y:row}),signal:AbortSignal.any([signal,AbortSignal.timeout(18000)])});
     if(!res.ok)throw Error();
     img=await createImageBitmap(await res.blob());
    }
    output[i].getContext('2d').drawImage(img,col*256-x,row*256-y,256,256);
    if(!cache)img.close();
   }catch{missing++}
   if(signal.aborted)return;
   msg('加载原始影像 '+(++done)+' / '+(jobs.length+done));
  }
 }
 await Promise.all(Array.from({length:6},worker));
 if(signal.aborted)return null;
 if(output.some(c=>!c.getContext('2d').getImageData(0,0,w,h).data.some((v,i)=>i%4===3&&v)))throw Error('有一期影像为空，请确认图源或切换时相。');
 return {meta,boxes:[],missing,canvases:output};
}
async function refreshList(value){
 const list=await api({action:'list'});rootPath=list.path;savedCount=list.rows.reduce((n,r)=>n+r.count,0);
 historyRows=list.rows;
 const select=$('labScene');
 select.replaceChildren(new Option('当前地图 · 固定 A 和当前 B','live'));
 if(list.hasDemo)select.add(new Option('福州实景 · 2026 年 1 月 → 11 月','demo'));
 for(const r of list.rows)select.add(new Option(r.date.replace('T',' ')+' · '+r.count+' 面 · '+date(r.meta.A.time)+' → '+date(r.meta.B.time),r.id));
 if(value==='demo'&&!list.hasDemo)value=list.rows[0]?.id||'live';
 select.value=value;
 return value;
}
async function loadScene(value){
 const select=$('labScene');
 if(dirty()&&!confirm('还有未保存的面，放弃本次修改并切换视野？')){select.value=active;return}
 const controller=new AbortController();loading=controller;busy=true;ui();msg('正在载入两期影像…');
 try{
  if(value==='demo')value=historyRows.find(r=>r.meta.grid==='geographic')?.id||'demo';
  const next=value==='live'?await capture(controller.signal):await api({action:'load',id:value==='demo'?null:value});
  if(controller.signal.aborted)return;
  if(next.id)value=next.id;
  const imgs=next.canvases||await Promise.all(next.images.map(async text=>{
   const img=new Image();img.src='data:image/png;base64,'+text;await img.decode();return img;
  }));
  if(controller.signal.aborted)return;
  delete next.images;delete next.canvases;
  clearOverlay();points=[];hover=null;images=imgs;scene=next;active=value;select.value=value;
  boxes=next.boxes.map(b=>({polygon:polygonOf(b),class:b.class}));saved=JSON.stringify(boxes);
  undo=[];selected=-1;drag=null;
  for(const key of ['A','B']){
   const s=next.meta[key];
   $('lab'+key).textContent=key+'　'+date(s.time)+'　'+(s.dataset||s.provider||'')+'　L'+next.meta.zoom;
  }
  $('labEngine').value=$('roofEngine').value;fit();detect();
  const {A,B}=scene.meta;
  if(next.id)msg('已恢复保存的两期影像和标注，可继续勾画。');
  else if(next.missing)msg('存在缺片，勾画时请避开空白处。',true);
  else if(!A.time||!B.time||A.time>=B.time)msg('请核实 A、B 的先后顺序。相同影像不能保存。',true);
  else msg(value==='demo'?'福州实景 · 可直接标注。标消亡时，请沿左图原屋顶勾画。':'按 A → B 判断，新增沿 B 期屋顶勾画，消亡沿 A 期屋顶勾画。');
 }catch(e){if(!controller.signal.aborted){select.value=active;msg(e.message||'影像载入失败，请重试。',true)}}
 finally{if(loading===controller){loading=null;busy=false;ui()}}
}
$('labScene').onchange=e=>loadScene(e.target.value);
$('labelOpen').onclick=async()=>{
 clearOverlay();points=[];hover=null;$('labEdges').checked=false;$('labAlpha').disabled=false;$('labAlpha').value=30;$('labAlphaValue').textContent='30%';$('labShow').checked=true;
 scene=null;images=[];boxes=[];saved='[]';selected=-1;undo=[];active='';busy=true;choice='gain';mode=0;
 panes.forEach(cv=>{cv.parentElement.hidden=false;cv.width=1});$('labView').textContent='双屏';
 $('labScene').replaceChildren();$('labA').textContent='A';$('labB').textContent='B';ui();dlg.showModal();
 try{
  const value=fixed&&S.info?'live':'demo';
  await loadScene(await refreshList(value));
 }catch(e){busy=false;msg(e.message,true);ui()}
};
$('labSave').onclick=async()=>{
 if(!scene||busy||points.length||!boxes.length)return;
 busy=true;ui();msg('正在保存两期原图和标注…');
 try{
  const data={action:'save',boxes,id:scene.id,revision:scene.revision,meta:scene.meta,demo:!!scene.demo};
  if(!scene.id&&!scene.demo)data.images=images.map(c=>c.toDataURL('image/png').split(',')[1]);
  const reply=await api(data);
  scene.id=reply.id;scene.revision=reply.revision;active=reply.id;saved=JSON.stringify(boxes);
  await refreshList(active);msg('已保存 '+boxes.length+' 个面。可关闭窗口继续换区域标注。');
 }catch(e){msg(e.message,true)}finally{busy=false;ui()}
};
$('labFolder').onclick=async()=>{const res=await post('/api/open',{path:rootPath});if(res.error)msg(res.error,true)};
function close(){
 if((busy&&!loading)||dirty()&&!confirm('还有未保存的面，确定放弃修改？'))return;
 if(loading){loading.abort();loading=null;busy=false}
 clearOverlay();points=[];hover=null;dlg.close();scene=null;images=[];boxes=[];saved='[]';drag=null;
}
$('labClose').onclick=close;
dlg.oncancel=e=>{e.preventDefault();if(drag){drag=null;paint()}else if(points.length)cancelDraft();else close()};
dlg.onkeydown=e=>{
 if(e.ctrlKey&&e.key.toLowerCase()==='s'){e.preventDefault();if(!busy&&!drag)$('labSave').click();return}
 if(busy||drag)return;
 if(e.key==='Enter'&&points.length){e.preventDefault();finish()}
 else if(e.ctrlKey&&e.key.toLowerCase()==='z'){e.preventDefault();$('labUndo').click()}
 else if(e.key==='Delete')$('labDelete').click();
 else if(/^[1-4]$/.test(e.key)){e.preventDefault();choose(kinds[+e.key-1].dataset.kind)}
};
window.addEventListener('beforeunload',e=>{if(dlg.open&&dirty()){e.preventDefault();e.returnValue=''}});
})();
