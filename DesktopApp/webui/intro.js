/* AngleDrop | free fall, capillary relaxation and tangent construction.
   This is a brand animation. No measurement data are used. */
(()=>{
 'use strict';
 const clamp=x=>Math.max(0,Math.min(1,x));
 const smooth=x=>{x=clamp(x);return x*x*(3-2*x)};
 const half=Math.PI/2, base=188, r0=50;
 const reduce=matchMedia('(prefers-reduced-motion: reduce)');
 let running=false;
 function play(replay=false){
   if(running||(!replay&&reduce.matches))return;
   const node=document.createElement('div');
   node.className='ad-intro'+(replay?' ad-replay':'');
   node.innerHTML=`
   <div class="ad-badge" aria-hidden="true">
    <svg viewBox="-325 0 650 243" xmlns="http://www.w3.org/2000/svg">
     <defs>
      <linearGradient id="ad-air" x1="0" y1="0" x2=".32" y2="1">
       <stop stop-color="#39abff"/><stop offset=".36" stop-color="#097ff3"/>
       <stop offset=".79" stop-color="#0040bd"/><stop offset="1" stop-color="#1c71ee"/>
      </linearGradient>
      <radialGradient id="ad-glass" cx=".35" cy=".22" r=".84">
       <stop stop-color="#bffeff" stop-opacity=".98"/><stop offset=".37" stop-color="#47d9ff" stop-opacity=".66"/>
       <stop offset=".79" stop-color="#063bd6" stop-opacity=".12"/><stop offset=".954" stop-color="#002079" stop-opacity=".46"/><stop offset="1" stop-color="#236ad5" stop-opacity=".06"/>
      </radialGradient>
      <linearGradient id="ad-rule">
       <stop stop-color="#2688fa" stop-opacity="0"/><stop offset=".25" stop-color="#248cff"/>
       <stop offset=".5" stop-color="#0357cc"/><stop offset=".75" stop-color="#248cff"/><stop offset="1" stop-color="#2688fa" stop-opacity="0"/>
      </linearGradient>
      <radialGradient id="ad-shadow"><stop stop-color="#227beb" stop-opacity=".48"/><stop offset="1" stop-color="#75bfff" stop-opacity="0"/></radialGradient>
      <radialGradient id="ad-glow"><stop stop-color="#8efbff"/><stop offset="1" stop-color="#3cccff" stop-opacity="0"/></radialGradient>
      <radialGradient id="ad-flare"><stop stop-color="white"/><stop offset="1" stop-color="#fff" stop-opacity="0"/></radialGradient>
      <clipPath id="ad-clip"><path data-part="shape"/></clipPath>
      <filter id="ad-blur" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="1.55"/></filter>
     </defs>
     <ellipse data-part="shadow" cy="190" rx="95" ry="12" fill="url(#ad-shadow)"/>
     <ellipse data-part="wake" fill="none" stroke="#37a2ff" stroke-width="1.3" cy="188"/>
     <g clip-path="url(#ad-clip)">
      <g data-part="lens">
       <circle r="1" fill="url(#ad-air)"/>
       <circle r="1" fill="url(#ad-glass)"/>
       <ellipse data-part="caustic" rx=".98" ry=".35" cx=".16" fill="url(#ad-glow)"/>
       <ellipse rx=".62" ry=".26" cy="-.67" fill="url(#ad-flare)" opacity=".61" transform="rotate(-17)"/>
       <path d="M-.86 -.16 A.86 .86 0 0 1 .32 -.80" fill="none" stroke="white" stroke-width=".019" opacity=".58"/>
       <path d="M-.76 -.39 Q-.66 -.63 -.35 -.74" fill="none" stroke="white" stroke-width=".082" stroke-linecap="round" opacity=".94"/>
       <path d="M.74 -.50 A.91 .91 0 0 1 .86 .24" fill="none" stroke="#d0f6ff" stroke-width=".025" opacity=".68"/>
       <circle r=".04" cx="-.18" cy="-.795" fill="#fff"/>
       <g data-part="glint"><ellipse rx=".13" ry="1.7" fill="url(#ad-flare)" opacity=".46" transform="rotate(28)"/></g>
      </g>
     </g>
     <path data-part="rim" fill="none" stroke="#0059c8" stroke-width="1" opacity=".55"/>
     <g data-part="rule">
      <rect x="-309" width="618" y="187.25" height="1.5" fill="url(#ad-rule)"/>
      <path d="M-149 185v6m19-6v6m19-6v6m19-8v10m184-10v10m19-8v6m19-6v6m19-6v6" stroke="#79b4ee" stroke-width="1"/>
     </g>
     <path data-part="shine" fill="none" stroke="#bffcff" stroke-linecap="round" stroke-width="2.25" filter="url(#ad-blur)"/>
     <g data-part="tangents" fill="none" stroke-linecap="round">
      <path data-part="lines" stroke="#076bde" stroke-width="1.75"/>
      <path data-part="arcs" stroke="#fff" stroke-width="1.9"/>
      <g fill="#0977f8" stroke="#fff" stroke-width="2"><circle data-part="left" cy="188" r="4.5"/><circle data-part="right" cy="188" r="4.5"/></g>
     </g>
    </svg>
    <div class="ad-type">AngleDrop</div>
   </div>
   <button class="ad-skip" type="button" aria-label="跳过开场动画">跳过</button>`;
   const parts=Object.fromEntries([...node.querySelectorAll('[data-part]')].map(el=>[el.dataset.part,el]));
   const set=(id,attrs)=>{for(const [k,v] of Object.entries(attrs))parts[id].setAttribute(k,v)};
   const title=node.querySelector('.ad-type'),badge=node.querySelector('.ad-badge');
   let raf=0,timer=0;
   function stop(){
     if(!running)return;
     running=false;cancelAnimationFrame(raf);clearTimeout(timer);
     removeEventListener('keydown',stop,true);removeEventListener('dragenter',stop,true);
     document.removeEventListener('visibilitychange',stop);
     node.remove();
   }
   function render(ms){
     const flight=clamp(ms/485),t=Math.max(0,ms-485)*.001;
     // Solve a damped contact-angle oscillation, conserving the volume
     // of a spherical cap V = pi*r^3*(2-3*cos(theta)+cos(theta)^3)/3.
     const angle=(102+77.98*Math.exp(-6.9*t)*(Math.cos(14.3*t)+.36*Math.sin(14.3*t)))*Math.PI/180;
     const c=Math.cos(angle),r=r0*Math.cbrt(4/(2-3*c+c*c*c));
     const gap=(1-flight*flight)*102;
     const cy=base+r*c-gap, a=r*Math.sin(angle),y=base-gap;
     const path='M'+(-a)+' '+y+' A'+r+' '+r+' 0 '+(angle>half?1:0)+' 1 '+a+' '+y+'Z';
     set('shape',{d:path});set('rim',{d:path,opacity:.58*smooth(ms/175)});
     set('lens',{transform:'translate(0 '+cy+') scale('+r+')',opacity:smooth(ms/175)});
     set('caustic',{cy:-c-.035});
     set('glint',{transform:'translate('+(-1.75+3.5*smooth((ms-610)/790))+' 0)'});
     set('shadow',{rx:67+36*flight,ry:10+5*(1-flight),opacity:.17+flight*.65});
     const wake=clamp(t/.62);
     set('wake',{rx:15+230*(1-(1-wake)**2),ry:1+21*wake,opacity:.56*Math.sin(Math.PI*Math.sqrt(wake))*(1-wake)});
     const line=smooth((ms-205)/645);
     set('rule',{transform:'scale('+line+' 1)',opacity:line});
     set('shine',{d:'M'+(-a*.92)+' 186.4 Q 0 183.8 '+(a*.92)+' 186.4',opacity:clamp(t*6)});
     const sweep=smooth((ms-810)/386),size=23;
     set('tangents',{opacity:Math.min(1,2*sweep)});
     set('left',{cx:-a});set('right',{cx:a});
     let lines='',arcs='';
     for(const dir of [-1,1]){
       const x=a*dir,dx=-dir*Math.cos(angle),dy=-Math.sin(angle);
       lines+='M'+(x-dx*10*sweep)+' '+(base-dy*10*sweep)+'L'+(x+dx*80*sweep)+' '+(base+dy*80*sweep);
       arcs+='M'+(x-dir*size)+' '+base+' A'+size+' '+size+' 0 0 '+(dir===1?1:0)+' '+(x-dir*size*Math.cos(angle*sweep))+' '+(base-size*Math.sin(angle*sweep));
     }
     set('lines',{d:lines});set('arcs',{d:arcs});
     const enter=smooth((ms-465)/520),exit=smooth((ms-1530)/320);
     title.style.opacity=enter;title.style.transform='translateY('+(1-enter)*12+'px)';
     badge.style.transform='translateY(-9%) scale('+(1+.035*exit)+')';
     node.style.opacity=1-exit;
   }
   const start=performance.now();
   const tick=now=>{
     const ms=Math.max(0,now-start);
     if(ms>=1850){stop();return}
     render(ms);raf=requestAnimationFrame(tick);
   };
   render(0);running=true;
   document.body.append(node);
   node.addEventListener('click',stop);
   addEventListener('keydown',stop,true);addEventListener('dragenter',stop,true);
   document.addEventListener('visibilitychange',stop);
   timer=setTimeout(stop,2200);
   raf=requestAnimationFrame(tick);
 }
 const again=document.getElementById('replayIntro');
 if(again)again.addEventListener('click',()=>{again.closest('dialog')?.close();play(true)});
 let seen=false;
 try{seen=sessionStorage.getItem('ad-intro-13')==='shown';sessionStorage.setItem('ad-intro-13','shown')}catch{}
 if(!seen)play();
})();
