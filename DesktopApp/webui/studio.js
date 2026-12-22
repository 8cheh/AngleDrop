'use strict';
const $=id=>document.getElementById(id);
const icons={
 photo:'M5 3h14a2 2 0 012 2v14a2 2 0 01-2 2H5a2 2 0 01-2-2V5a2 2 0 012-2ZM3 17l5-5 4 4 3-3 6 6M16 8a1.6 1.6 0 11-3.2 0 1.6 1.6 0 013.2 0',
 movie:'M4 5h10a2 2 0 012 2v10a2 2 0 01-2 2H4a2 2 0 01-2-2V7a2 2 0 012-2Zm12 5 6-4v12l-6-4',
 help:'M22 12a10 10 0 11-20 0 10 10 0 0120 0ZM9 9a3 3 0 116 0c0 2-3 2-3 4.5m0 3v.3',
 plus:'M12 4v16M4 12h16',minus:'M4 12h16',expand:'M4 9V4h5m6 0h5v5m0 6v5h-5m-6 0H4v-5',
 export:'M12 15V2m-5 5 5-5 5 5M5 10H4a1 1 0 00-1 1v9a1 1 0 001 1h16a1 1 0 001-1v-9a1 1 0 00-1-1h-1',
 camera:'M3 7h4l2-3h6l2 3h4a1 1 0 011 1v11a1 1 0 01-1 1H3a1 1 0 01-1-1V8a1 1 0 011-1Zm13 6a4 4 0 11-8 0 4 4 0 018 0Z',
 table:'M3 4h18v16H3zM3 9h18M3 15h18M10 9v11',code:'m8 6-6 6 6 6m8-12 6 6-6 6M14 3l-4 18',prev:'m15 5-7 7 7 7',next:'m9 5 7 7-7 7',run:'M20 10a8 8 0 10-1.8 7M20 4v6h-6',close:'M5 5l14 14M19 5 5 19'
};
function label(el,key,txt=''){
 const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');
 const path=document.createElementNS(svg.namespaceURI,'path');
 for(const [k,v] of Object.entries({viewBox:'0 0 24 24',stroke:'currentColor','stroke-width':1.75,'stroke-linejoin':'round','stroke-linecap':'round',fill:'none','aria-hidden':'true'}))svg.setAttribute(k,v);
 path.setAttribute('d',icons[key]);svg.append(path);el.replaceChildren(svg,document.createTextNode(txt));
}
document.querySelectorAll('[data-icon]').forEach(el=>label(el,el.dataset.icon,el.textContent));
const state={video:false,files:[],idx:0,rows:[],i:0,media:null,job:null,demo:true,dirty:false,manual:false,plane:null,z:1,px:0,py:0,marks:true,w:0,h:0,seq:0,busy:false};
const S=state, scene=$('scene'),viewport=$('viewport'),fmt=(n,d=2)=>Number.isFinite(n)?n.toFixed(d):'—',deg=n=>Number.isFinite(n)?fmt(n)+'°':'—';
const frame=()=>S.rows[S.i], fps=()=> Number($('rate').value)>0?Number($('rate').value):S.fps;
const planeName=source=>({horizon:'基板明暗过渡',reflection:'双侧倒影交界',upper_auto:'基板上沿',upper_bright:'基板上沿 · 亮液滴',upper_dark:'基板上沿 · 暗液滴',manual:'手动指定'})[source]||'—';
const set=(key,v)=>$(key).textContent=v;
const sel=(key,value)=>{$(key).classList.toggle('active',value);$(key).setAttribute('aria-pressed',value?'true':'false')};
const clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
let toastId,requestId=0;
function toast(msg){clearTimeout(toastId);set('toast',msg);$('toast').hidden=false;toastId=setTimeout(()=>$('toast').hidden=true,4800)}
async function api(url,opts){
 const r=await fetch(url,opts);const ans=await r.json().catch(()=>({error:r.status===413?'文件超过 1 GB':'服务无法响应，请重试'}));
 if(!r.ok||ans.error)throw Error(ans.error||String(r.status));return ans;
}
function busy(on,message='正在识别接触线'){
 S.busy=on;$('progress').hidden=!on;set('status',message);$('meter').removeAttribute('value');
 for(const id of ['load','camera','run','manual','auto','reset','movie','photo','window','demo','lift','lower','startY','endY'])$(id).disabled=on;
 if(S.demo&&S.video){$('load').disabled=false;$('photo').disabled=false}
 $('stop').hidden=!S.video;$('save').disabled=on||!S.rows.length||S.dirty;
 $('probe').disabled=on||!S.media||frame()?.avg==null||S.dirty;
 $('menu').hidden=true;
}
function forget(){
 if(S.job){fetch('/lab/video/'+S.job,{method:'DELETE'}).catch(()=>{});S.job=null}
}
function setup(video){
 S.video=video;document.body.classList.toggle('video',video);
 set('title',video?'视频分析':'接触角测量');set('demoTag',video?'模拟序列':'模拟样图');
 label($('load'),'plus',video?'导入视频':'导入图像');
 $('videoOpts').hidden=!video;$('file').multiple=!video;
 $('file').accept=video?'video/*,.mkv,.avi,.webm,.mov':'image/*,.tiff,.tif,.bmp';
 sel('photo',!video);sel('movie',video);$('filtered').checked=false;$('rate').value='';
 $('timeline').hidden=true;$('jitrow').hidden=true;
}
async function asImage(src){
 const im=new Image();
 await new Promise((resolve,reject)=>{
   im.onload=resolve;
   im.onerror=()=>reject(Error('图像预览解码失败，请检查文件格式或重试。'));
   im.src=src;
 });
 return im;
}
async function frameImage(job,index){
 const r=await fetch('/lab/video/'+job+'/frame/'+index,{cache:'no-store'});
 if(!r.ok){
   const msg=await r.json().catch(()=>null);
   throw Error(msg?.error||'预览请求失败，状态码 '+r.status);
 }
 const blob=await r.blob();
 if(!blob.size||!blob.type.startsWith('image/'))throw Error('没有收到有效的预览图像。');
 const url=URL.createObjectURL(blob);
 try{return await asImage(url)}finally{URL.revokeObjectURL(url)}
}
function sourceName(){return S.demo?(S.video?'球冠振荡 · 示例视频':'球冠液滴 · 示例图像'):S.files[S.idx]?.name||'测量记录'}
function resetView(){S.z=1;S.px=S.py=0;draw()}
function clearCard(){
 S.rows=[];S.i=0;S.dirty=false;S.plane=null;S.manual=false;
 $('edit').hidden=$('dragHint').hidden=$('timeline').hidden=true;
 $('warning').hidden=true;sel('manual',false);sel('auto',true);
 show(true);
}
async function load(files=[],video=S.video){
 if(S.busy&&!(S.demo&&S.video))return;
 forget();S.seq++;S.files=files;S.idx=0;S.demo=!files.length;
 setup(video);$('demoTag').hidden=!S.demo;
 const tray=$('tray');tray.replaceChildren();tray.hidden=files.length<2;
 files.forEach((f,i)=>{
  if(video||files.length===1)return;
  const b=document.createElement('button'),im=new Image();b.title=f.name;
  const url=URL.createObjectURL(f);im.src=url;im.alt=f.name; im.onload=im.onerror=()=>URL.revokeObjectURL(url);b.append(im);b.onclick=()=>{if(!S.busy)select(i)};tray.append(b);
 });
 await select(0);
}
async function select(index){
 S.idx=index;S.media=null;clearCard();resetView();marks(true);
 [...$('tray').children].forEach((e,i)=>e.classList.toggle('selected',i===index));
 label($('filedesc'),S.video?'movie':'photo',sourceName());
 busy(true);
 try{
  if(!S.video){
   const file=S.demo?await(await fetch('/lab/sample.png')).blob():S.files[index];
   S.file=file;
   const url=URL.createObjectURL(file);
   try{S.media=await asImage(url)}catch{}finally{URL.revokeObjectURL(url)}
   if(S.media){S.w=S.media.naturalWidth;S.h=S.media.naturalHeight;draw()}
  }
  await analyze();
 }catch(e){toast(e.message);busy(false)}
}
function config(){
 const form=new FormData();
 if(S.manual&&S.plane)form.append('plane',JSON.stringify(S.plane));
 if(S.video){
  if(S.demo)form.append('sample','1');else form.append('file',S.files[0]);
  form.append('window',$('window').value);
 }else form.append('file',S.file,'image');
 return form;
}
async function analyze(){
 const seq=++S.seq;busy(true,S.video?'正在定位基线…':'正在测量…');forget();
 S.rows=[];S.dirty=false;S.i=0;$('timeline').hidden=true;
 if(!S.manual)S.plane=null;
 if(S.video)set('videoTip','自动识别液滴明暗方向，固定机位全片测量。');
 show(true);
 try{
  const form=config();
  if(S.video){
   const job=await api('/lab/video',{method:'POST',body:form});
   if(seq!==S.seq){fetch('/lab/video/'+job.id,{method:'DELETE'});return}
   S.job=job.id;S.w=job.w;S.h=job.h;S.fps=job.fps;
   let previewError='';
   const preview=async i=>{
     try{const result=await frameImage(job.id,i);previewError='';return result}
     catch(e){previewError=e.message;return null}
   };
   const initial=await preview(0);
   if(seq!==S.seq)return;
   S.media=initial;draw();
   for(;;){
    const res=await api('/lab/video/'+job.id);
    if(seq!==S.seq)return;
    if(res.source){
     $('meter').value=res.done/res.n;set('status','逐帧测量   '+res.done+' / '+res.n);
     set('origin',planeName(res.source));
    }else set('status','正在检测基板与液滴明暗…');
    if(res.status==='done'){
     // Open on the first measurable frame, preserving the original frame numbers.
     const first=Math.max(0,res.rows.findIndex(row=>row.avg!=null));
     if(first||!S.media){
       const image=await preview(first);
       if(seq!==S.seq)return;
       S.media=image;
     }
     S.i=first;S.rows=res.rows;S.window=res.window;$('timeline').hidden=false;
     $('frame').max=S.rows.length-1;$('frame').value=first;
     $('smoothKey').hidden=S.window===1;$('filtered').disabled=S.window===1;
     if(S.window===1)$('filtered').checked=false;
     const codec=job.decoder==='AVI-DIB'?'未压缩 AVI · ':'';
     set('videoTip',codec+'已锁定全片基线 · '+S.rows.filter(r=>r.avg!=null).length+' / '+S.rows.length+' 帧可测。文件帧率 '+fmt(S.fps,2)+' fps，请按实际采集频率核对。');
     if(!S.media)toast('测量已完成，数据可导出。预览失败，'+previewError);
     break;
    }
    await new Promise(resolve=>setTimeout(resolve,260));
    if(seq!==S.seq)return;
   }
  }else{
   const r=await api('/lab/image',{method:'POST',body:form});
   if(seq!==S.seq)return;
   S.rows=[r.row];S.w=r.w;S.h=r.h;
   if(r.preview)S.media=await asImage(r.preview);
  }
  if(seq!==S.seq)return;
  const a=frame();S.plane=[a.b,a.k*(S.w-1)+a.b];fillEnds();
  $('warning').hidden=true;show();draw();chart();
 }catch(e){
  if(seq!==S.seq)return;
  S.rows=[];show(true);draw();set('warning',e.message);$('warning').hidden=false;
 }finally{if(seq===S.seq)busy(false)}
}
function addFact(k,v){const div=document.createElement('div'),b=document.createElement('b');b.textContent=v;div.append(k,b);$('more').append(div)}
function show(empty=false){
 const a=frame()||{},smooth=S.video&&$('filtered').checked&&S.window!==1;
 const val=k=>smooth?a['smooth'+k[0].toUpperCase()+k.slice(1)]:a[k];
 const ok=!empty&&!S.dirty&&a.avg!=null;
 for(const key of ['avg','left','right'])set(key,ok?deg(val(key)):'—');
 set('diff',ok?deg(Math.abs(val('left')-val('right'))):'—');
 set('meanLabel',smooth?'平均接触角 · 平滑':'平均接触角');
 set('width',ok?fmt(a.width,1)+' px':'—');
 set('rms',ok?fmt(Math.hypot(a.rmsL,a.rmsR)/Math.SQRT2,3)+' px':'—');
 set('size',S.media?S.w+' × '+S.h+' px':'');
 const notes=(a.warning||'').split('；').filter(Boolean);
 const weighted=notes.includes('宽窗偏离圆弧，已增加近端权重');
 const warn=notes.filter(v=>v!=='宽窗偏离圆弧，已增加近端权重').join('；');
 set('quality',S.dirty?'待重新测量':!ok?(empty?'未测量':'缺测'):warn?'请复核':S.demo?'示例数据':weighted?'已测量 · 近端加权':'已测量');
 $('quality').className=ok?(warn?'review':'ok'):'';
 set('origin',S.manual?'手动指定':planeName(a.source));
 $('more').replaceChildren();
 $('probe').disabled=!ok||S.busy||!S.media;
 const p=ok?a.probe:null;
 set('probeResult',p?'上移 '+deg(p.up)+' · 下移 '+deg(p.down)+'。相对原始平均角最大变化 '+fmt(p.max,3)+'°。'+(p.max>.1?'超过 0.1°，请复核接触线。':'仅反映基线影响。'):'');
 $('probeResult').classList.toggle('caution',Boolean(p&&p.max>.1));
 if(ok){
   addFact('液滴明暗',a.polarity==='bright'?'亮于背景':'暗于背景');
   addFact('拟合模式',a.pooled?'整圆校验':'左右独立拟合');
   if(weighted)addFact('拟合调整','宽窗偏离圆弧，已增加近端权重');
   addFact('轮廓点数',String(a.points));
   addFact('基线中心高度',fmt(a.b+a.k*S.w*.5)+' px');
   addFact('基线倾角',deg(Math.atan(a.k)*180/Math.PI));
   addFact('左侧局部灵敏度',a.sensitivityL?fmt(a.sensitivityL,3)+' °/px':'—');
   addFact('右侧局部灵敏度',a.sensitivityR?fmt(a.sensitivityR,3)+' °/px':'—');
   addFact('左接触点',fmt(a.x1,1)+' , '+fmt(a.y1,1));
   addFact('右接触点',fmt(a.x2,1)+' , '+fmt(a.y2,1));
   if(S.video){addFact('原始平均角',deg(a.avg));if(S.window>1)addFact('平滑平均角',deg(a.smoothAvg))}
 }
 set('warning',S.dirty?'设置已更改，请重新测量后查看结果。':warn);
 $('warning').hidden=!S.dirty&&!warn;$('save').disabled=S.dirty||!S.rows.length;
 label($('run'),'run',S.video?'重新分析':'重新测量');
 if(S.video&&S.rows.length){
   let n=0,sum=0;
   for(let i=1;i<S.rows.length;i++){
    const k=smooth?'smoothAvg':'avg',x=S.rows[i-1][k],y=S.rows[i][k];
    if(Number.isFinite(x)&&Number.isFinite(y)){n++;sum+=(y-x)**2}
   }
   $('jitrow').hidden=false;set('jit',n?fmt(Math.sqrt(sum/n),3)+'°':'—');
   set('stamp','帧 '+S.i+(fps()?'　'+fmt(S.i/fps(),3)+' s':''));
 }else $('jitrow').hidden=true;
}
function prep(el){
 const px=Math.min(3,window.devicePixelRatio||1),w=el.clientWidth,h=el.clientHeight;
 el.width=Math.round(w*px);el.height=Math.round(h*px);
 const c=el.getContext('2d');c.scale(px,px);return {w,h,c};
}
function imageBox(w,h){
 const z=Math.min(w/S.w,h/S.h)*S.z;
 const x=(w-S.w*z)/2+S.px,y=(h-S.h*z)/2+S.py;
 return {x,y,z};
}
const xy=(x,y)=>[x+.5,y+.5];
function overlay(c,z,output=false){
 const a=frame(),s=1/z;
 if(!S.marks&&!output)return;
 const plane=(S.manual&&S.plane)?S.plane:a?[a.b,a.b+a.k*(S.w-1)]:null;
 if(!plane)return;
 function line(x1,y1,x2,y2,col,size,dash=[]){
  c.beginPath();c.strokeStyle=col;c.lineWidth=size*s;c.setLineDash(dash.map(n=>n*s));
  c.moveTo(...xy(x1,y1));c.lineTo(...xy(x2,y2));c.stroke();c.setLineDash([]);
 }
 function dot(x,y,r,col){
  c.beginPath();c.arc(...xy(x,y),r*s,0,Math.PI*2);c.fillStyle=col;c.fill();
  c.lineWidth=1.8*s;c.strokeStyle='#fff';c.stroke();
 }
 const base='#087fff';
 c.lineCap='round';
 line(0,plane[0],S.w-1,plane[1],'#ffffff8c',3.4);
 line(0,plane[0],S.w-1,plane[1],base,1.7);
 if(S.manual&&!output)for(const v of [.055,.945])dot(v*(S.w-1),plane[0]+(plane[1]-plane[0])*v,7,base);
 if(!a||S.dirty||a.avg==null)return;
 const rot=Math.atan(a.k);
 const len=Math.min(S.w*.145,a.width*.29,S.h*.32);
 for(const side of [0,1]){
   const x=side?a.x2:a.x1, y=side?a.y2:a.y1, angle=side?a.right:a.left;
   const rad=angle*Math.PI/180,dir=side?-1:1;
   const start=side?Math.PI+rot:rot,end=start-dir*rad;
   if(a.traces){
     c.strokeStyle='#23d9c1';c.lineWidth=2*s;c.beginPath();
     for(const p of a.traces[side])c.lineTo(...xy(...p));c.stroke();
   }
   const dx=len*Math.cos(end),dy=len*Math.sin(end);
   line(x-dx*.16,y-dy*.16,x+dx,y+dy,'#ff9a25',2.3);
   const mid=start-dir*.5*rad;
   c.beginPath();c.arc(...xy(x,y),len*.37,start,end,!side);c.lineWidth=1.8*s;c.strokeStyle='#ffad36';c.stroke();
   dot(x,y,5,'#09b7a7');
   const f=clamp(S.w*z*.018,12,16),fw=f*5.0;
   // Keep small contact regions unobstructed, including in an exported PNG.
   const outside=a.width*z<fw*3.65;
   const room=fw*.5+Math.max(f*1.7,Math.abs(dx)*z+f*.7);
   const tx=clamp(outside?x*z-dir*room:(x+Math.cos(mid)*len*.69)*z,fw*.55,S.w*z-fw*.55);
   const ty=clamp(outside?y*z-f*2.6:(y+Math.sin(mid)*len*.69)*z,f*1.12,S.h*z-f*1.12);
   if(outside){
     const ex=tx+dir*fw*.31,ey=ty+f*.91;
     line(x-dir*6*s,y-3*s,ex*s,ey*s,'#ffffffdf',2.4);
     line(x-dir*6*s,y-3*s,ex*s,ey*s,'#078e91',1.15);
   }
   c.save();c.scale(s,s);c.fillStyle='#16263ed9';c.beginPath();c.roundRect(tx-fw/2,ty-f*.96,fw,1.92*f,8);c.fill();
   c.fillStyle='white';c.textAlign='center';c.textBaseline='middle';c.font='600 '+f+'px "Segoe UI", sans-serif';c.fillText(deg(angle),tx,ty);c.restore();
 }
}
function draw(){
 const {w,h,c}=prep(scene);set('percent',Math.round(S.z*100)+'%');
 scene.className=S.manual?'drag':S.z>1?'grab':'';
 if(!S.media||!w||!h)return;
 const {x,y,z}=imageBox(w,h);c.translate(x,y);c.scale(z,z);c.beginPath();c.rect(0,0,S.w,S.h);c.clip();
 c.drawImage(S.media,0,0,S.w,S.h);overlay(c,z);
}
function chart(){
 if(!S.video||!S.rows.length||$('timeline').hidden)return;
 const {w,h,c}=prep($('chart'));if(!w)return;
 const vals=S.rows.map(a=>a.avg).filter(Number.isFinite);
 const lo=Math.min(...vals),hi=Math.max(...vals),range=Math.max(.4,hi-lo)*1.24,cen=(lo+hi)/2;
 const tx=i=>48+(w-62)*i/Math.max(1,S.rows.length-1),ty=v=>h*.5-(v-cen)*(h-18)/range;
 c.font='11px "Segoe UI"';c.textBaseline='middle';c.fillStyle='#667284';
 for(let k=-1;k<=1;k++){
  const val=cen+(k*.43)*range,y=ty(val);
  c.fillText(fmt(val,range>12?0:1)+'°',0,y);c.strokeStyle='#e8ebef';
  c.beginPath();c.moveTo(47,y);c.lineTo(w-10,y);c.stroke();
 }
 for(const key of S.window>1?['avg','smoothAvg']:['avg']){
  c.beginPath();let prev=false;
  S.rows.forEach((r,i)=>{const v=r[key];if(!Number.isFinite(v)){prev=false;return}
    if(prev)c.lineTo(tx(i),ty(v));else c.moveTo(tx(i),ty(v));prev=true});
  c.strokeStyle=key==='avg'&&S.window>1?'#aab5c4':'#0677ed';c.lineWidth=key==='avg'?1.5:2;c.stroke();
 }
 const x=tx(S.i);c.strokeStyle='#293344';c.beginPath();c.lineWidth=1;c.moveTo(x,8);c.lineTo(x,h-8);c.stroke();
 if(frame().avg!=null){c.beginPath();c.arc(x,ty($('filtered').checked?frame().smoothAvg:frame().avg),4,0,2*Math.PI);c.fillStyle='#0279f0';c.fill()}
}
let handle=null;
function coords(e){
 const r=scene.getBoundingClientRect(),b=imageBox(r.width,r.height);
 return [(e.clientX-r.left-b.x)/b.z,(e.clientY-r.top-b.y)/b.z];
}
scene.onpointerdown=e=>{
 if(!S.media||S.busy)return;const [x,y]=coords(e);
 scene.setPointerCapture(e.pointerId);handle={x:e.clientX,y:e.clientY,x0:S.px,y0:S.py};
 if(S.manual&&S.marks){
  const ratio=x/S.w;
  const pos=S.plane[0]*(1-ratio)+S.plane[1]*ratio;
  if(Math.abs(y-pos)<.075*S.h||S.z===1)handle.end=ratio<.5?0:1;
 }
};
scene.onpointermove=e=>{
 if(!handle)return;
 if(handle.end!=null){
  const j=handle.end,ratio=clamp(coords(e)[0]/S.w,0,1);
  const d=Math.max(.05,j?ratio:1-ratio);
  S.plane[j]=clamp((coords(e)[1]-(1-d)*S.plane[1-j])/d,0,S.h-1);fillEnds();changed();
 }else if(S.z>1){
  S.px=clamp(handle.x0+e.clientX-handle.x,-scene.clientWidth*(S.z-1)/2,scene.clientWidth*(S.z-1)/2);
  S.py=clamp(handle.y0+e.clientY-handle.y,-scene.clientHeight*(S.z-1)/2,scene.clientHeight*(S.z-1)/2);draw();
 }
};
scene.onpointerup=scene.onpointercancel=()=>handle=null;
function zoom(f){S.z=clamp(S.z*f,1,8);if(S.z===1)resetView();else draw()}
scene.onwheel=e=>{if(e.ctrlKey||S.z>1){e.preventDefault();zoom(e.deltaY>0?.8:1.25)}};
$('bigger').onclick=()=>zoom(1.25);$('smaller').onclick=()=>zoom(.8);$('percent').onclick=resetView;scene.ondblclick=()=>S.z>1?resetView():zoom(2);
function expand(){document.querySelector('.viewer').classList.toggle('big');resetView()}
$('expand').onclick=expand;
function marks(on){S.marks=on;sel('marked',on);sel('original',!on);$('dragHint').hidden=!(S.manual&&on);draw()}
$('marked').onclick=()=>marks(true);$('original').onclick=()=>marks(false);
function changed(){S.dirty=true;show();draw()}
function fillEnds(){if(S.plane)['startY','endY'].forEach((k,j)=>{$(k).max=S.h-1;$(k).value=fmt(S.plane[j],2)})}
function manual(on){
 if(!S.media)return toast('请先导入可读取的文件');
 if(S.manual===on)return;
 S.manual=on;sel('manual',on);sel('auto',!on);$('edit').hidden=!on;
 if(on){if(!S.plane)S.plane=[S.h*.78,S.h*.78];fillEnds()}
 marks(true);changed();
}
$('manual').onclick=()=>manual(true);$('auto').onclick=()=>manual(false);
for(const [j,id] of ['startY','endY'].entries())$(id).onchange=()=>{S.plane[j]=clamp(+$(id).value,0,S.h-1);fillEnds();changed()};
for(const [j,id] of ['lift','lower'].entries())$(id).onclick=()=>{S.plane=S.plane.map(v=>clamp(v+(j?.1:-.1),0,S.h-1));fillEnds();changed()};
$('reset').onclick=()=>{manual(false);$('window').value='9';$('rate').value='';$('filtered').checked=false;resetView();marks(true);analyze()};
$('run').onclick=analyze;$('window').onchange=changed;
$('filtered').onchange=()=>{show();chart();if($('filtered').checked)toast('数字显示平滑值，图上标注保留原始帧角度')};
$('rate').onchange=()=>{if(!$('rate').validity.valid)$('rate').value='';show()};
$('probe').onclick=async()=>{
 const a=frame();
 if(S.busy||S.dirty||a?.avg==null||!S.media)return;
 const box=document.createElement('canvas');box.width=S.w;box.height=S.h;
 const ends=[a.b,a.b+a.k*(S.w-1)];
 $('probe').disabled=true;set('probeResult','正在重新拟合当前帧…');
 try{
  box.getContext('2d').drawImage(S.media,0,0);
  const png=await new Promise(done=>box.toBlob(done,'image/png'));
  if(!png)throw Error('未能读取画面');
  const test=async dy=>{
   const data=new FormData();data.append('file',png,'original.png');
   data.append('plane',JSON.stringify(ends.map(y=>y+dy)));
   return (await api('/lab/image',{method:'POST',body:data})).row.avg;
  };
  const [up,down]=await Promise.all([test(-.2),test(.2)]);
  a.probe={up,down,max:Math.max(Math.abs(up-a.avg),Math.abs(down-a.avg))};
  if(frame()===a&&!S.dirty)show();
 }catch(e){if(frame()===a&&!S.dirty)set('probeResult','无法完成复测 · '+e.message)}
 finally{if(frame()===a)$('probe').disabled=S.busy||S.dirty}
};
$('guide').onclick=()=>$('info').showModal();
$('photo').onclick=()=>{if(S.video)load([],false)};
$('movie').onclick=()=>{if(!S.video)load([],true)};
$('demo').onclick=()=>load([]);
$('load').onclick=()=>$('file').click();
function importFiles(files){
 if(!files.length||(S.busy&&!(S.demo&&S.video)))return;
 const vid=/\.(mp4|avi|webm|mkv|mov|m4v)$/i.test(files[0].name)||files[0].type.startsWith('video/');
 if(vid&&files.length>1)return toast('请一次只选择一段视频');
 if(files.some(f=>f.size>=1024**3))return toast('单个文件须小于 1 GB');
 load(files,vid);
}
$('file').onchange=e=>{importFiles([...e.target.files]);e.target.value=''};
document.addEventListener('paste',e=>{if(e.clipboardData.files.length)importFiles([...e.clipboardData.files])});
window.ondragover=e=>{e.preventDefault();$('drop').hidden=false};
window.ondragleave=e=>{if(!e.relatedTarget)$('drop').hidden=true};
window.ondrop=e=>{e.preventDefault();$('drop').hidden=true;importFiles([...e.dataTransfer.files])};
$('stop').onclick=()=>{S.seq++;forget();S.rows=[];busy(false);show(true);draw();toast('分析已取消')};
let seekTimer;
function seek(i){
 if(!S.job||!S.rows.length||S.busy)return;
 const job=S.job,token=++requestId;clearTimeout(seekTimer);
 const j=clamp(Math.round(i),0,S.rows.length-1);$('frame').value=j;
 seekTimer=setTimeout(async()=>{
  try{
   const im=await frameImage(job,j);
   if(token!==requestId||job!==S.job)return;
   S.i=j;S.media=im;show();draw();chart();
  }catch(e){
    if(token===requestId&&job===S.job){$('frame').value=S.i;toast(e.message||'当前帧无法解码')}
  }
 },35);
}
$('frame').oninput=e=>seek(+e.target.value);
$('prev').onclick=()=>seek(S.i-1);$('next').onclick=()=>seek(S.i+1);
$('chart').onclick=e=>seek((e.offsetX-48)/($('chart').clientWidth-62)*(S.rows.length-1));
function download(blob,ext,stem=sourceName().replace(/\.[^.]*$/,'')){
 const url=URL.createObjectURL(blob),a=document.createElement('a');
 a.href=url;a.download=stem+'_'+ext;document.body.append(a);a.click();a.remove();
 setTimeout(()=>URL.revokeObjectURL(url),15000);
}
$('save').onclick=e=>{e.stopPropagation();$('menu').hidden=!$('menu').hidden;$('save').setAttribute('aria-expanded',String(!$('menu').hidden));$('png').disabled=!S.media||frame()?.avg==null};
document.onclick=()=>{$('menu').hidden=true;$('save').setAttribute('aria-expanded','false')};
$('png').onclick=()=>{
 const shot=document.createElement('canvas');shot.width=S.w;shot.height=S.h;
 const c=shot.getContext('2d');c.drawImage(S.media,0,0);overlay(c,Math.min(1,920/S.w),true);
 shot.toBlob(b=>download(b,'标注_'+S.i+'.png'));
};
const meta=()=>({version:'1.3.1',mode:'precision',file:sourceName(),sample:S.demo,width:S.w,height:S.h,
 fileFPS:S.video?S.fps:null,acquisitionHz:S.video?fps():null,smoothingFrames:S.video?S.window:1,manual:S.manual});
$('json').onclick=()=>download(new Blob([JSON.stringify({...meta(),rows:S.rows},null,2)],{type:'application/json'}),'记录.json');
$('csv').onclick=()=>{
 const keys=['left','right','avg','smoothLeft','smoothRight','smoothAvg','k','b','x1','y1','x2','y2','width','rmsL','rmsR','points','sensitivityL','sensitivityR','source','pooled','warning'];
 const head='帧号,采集时间_s,采集帧率_Hz,平滑窗口_帧,原始左角_deg,原始右角_deg,原始平均角_deg,平滑左角_deg,平滑右角_deg,平滑平均角_deg,基线斜率,基线截距_px,左x_px,左y_px,右x_px,右y_px,接触宽度_px,左残差_px,右残差_px,取点数,左灵敏度_deg_per_px,右灵敏度_deg_per_px,基线来源,整圆校验,复核提示,模拟数据';
 const rows=S.rows.map((r,i)=>[i,S.video&&fps()?i/fps():'',S.video?fps():'',S.video?S.window:1,...keys.map(k=>r[k]),S.demo,r.probe?.up,r.probe?.down,r.probe?.max,r.polarity].map(v=>typeof v==='string'?'"'+v.replaceAll('"','""')+'"':v??'').join(','));
 const extra=',上移0.2px平均角_deg,下移0.2px平均角_deg,基线复测最大变化_deg,液滴明暗';
 download(new Blob(['\ufeff'+[head+extra,...rows].join('\r\n')],{type:'text/csv'}),'测量.csv');
};
let stream,rec,chunks=[];
$('camera').onclick=async()=>{
 if(!navigator.mediaDevices?.getUserMedia)return toast('当前环境无法使用相机，请从浏览器打开本地地址');
 try{
  stream=await navigator.mediaDevices.getUserMedia({video:{width:{ideal:1920},height:{ideal:1080}},audio:false});
  $('live').srcObject=stream;$('cam').showModal();$('record').hidden=!window.MediaRecorder;
 }catch{toast('未连接相机或未授予相机权限')}
};
$('camClose').onclick=()=>$('cam').close();
$('cam').onclose=()=>{
 if(rec?.state==='recording')rec.stop();
 stream?.getTracks().forEach(t=>t.stop());$('live').srcObject=null;
};
$('snap').onclick=()=>{
 const v=$('live'),shot=document.createElement('canvas');if(!v.videoWidth)return;
 shot.width=v.videoWidth;shot.height=v.videoHeight;shot.getContext('2d').drawImage(v,0,0);
 shot.toBlob(blob=>{const f=new File([blob],'相机照片.png',{type:'image/png'});download(f,'原片.png','相机');load([f],false)});
 $('cam').close();
};
$('record').onclick=()=>{
 if(rec?.state==='recording'){rec.stop();return}
 chunks=[];rec=new MediaRecorder(stream);rec.ondataavailable=e=>chunks.push(e.data);
 rec.onstop=()=>{
  $('snap').disabled=false;set('record','开始录像');$('cam').close();
  const ext=rec.mimeType.includes('mp4')?'mp4':'webm';
  const f=new File(chunks,['相机录像.'+ext].join(''),{type:rec.mimeType});
  download(f,'原片.'+ext,'相机');load([f],true);
 };
 rec.start();$('snap').disabled=true;set('record','停止并分析');
};
window.addEventListener('keydown',e=>{
 if(e.key==='Escape'){
  $('menu').hidden=true;
  if(document.querySelector('.viewer.big'))expand();
 }
});
new ResizeObserver(()=>{draw();chart()}).observe(viewport);
window.addEventListener('pagehide',()=>{if(S.job)fetch('/lab/video/'+S.job,{method:'DELETE',keepalive:true}).catch(()=>{})});
load([],false);
