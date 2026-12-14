/* SPOF-Bench lazy Three.js loader & Canvas2D hero lattice */
const D=document,W=window,$=id=>D.getElementById(id),qa=(p,s)=>p.querySelectorAll(s),on=(e,v,f,o)=>e?.addEventListener(v,f,o),rAF=requestAnimationFrame;
const rm=()=>Boolean(W.matchMedia?.("(prefers-reduced-motion: reduce)").matches);
let modP;
const loadThree=()=>(modP||=import("./spof-three.js").catch(e=>{modP=0;throw e;}));

function initHero(id){
  const el=$(id);if(!el)return;
  const c=D.createElement("canvas"),g=c.getContext("2d");if(!g)return;
  c.style.cssText="display:block;width:100%;height:100%";el.appendChild(c);
  const RED="#f87171",GRN="#34d399",M=Math,TAU=6.2832,TAN=M.tan(.36652),t0=performance.now();
  const pts=[[-5.8,1.2,-1.6],[-4.2,1.3,-.6],[-2.5,1.1,-1.4],[-1,1.3,-.4],[1.1,1.2,-.8],[2.7,1.3,-1.5],[4.3,1.1,-.5],[5.9,1.2,-1.3],[-4.8,-.9,-1.1],[-1.7,-.9,-1],[1.8,-.9,-1.2],[4.9,-.9,-1]];
  const curves=[[0,8],[1,8],[2,9],[3,9],[4,10,1],[5,10,1],[6,10,1],[7,11]].map(([ai,bi,red],i)=>{
    const a=pts[ai],b=pts[bi];
    return{a,b,red,m:[(a[0]+b[0])/2,(a[1]+b[1])/2-.15,(a[2]+b[2])/2+.35],off:i*.17,spd:red?.22:.14};
  });
  let w=1,h=1,dpr=1,cx=0,cy=1.4,tx=0,ty=0,raf=0,vis=1;
  const qPt=(k,u)=>{const m=1-u,a=m*m,b=2*m*u,d=u*u;return[a*k.a[0]+b*k.m[0]+d*k.b[0],a*k.a[1]+b*k.m[1]+d*k.b[1],a*k.a[2]+b*k.m[2]+d*k.b[2]];};

  function draw(t){
    const redM=rm();
    if(!redM){cx+=(tx*1.4-cx)*.035;cy+=(1.35-ty*.9-cy)*.035;}
    const ry=redM?0:M.sin(t*.12)*.05,co=M.cos(ry),si=M.sin(ry);
    const fx=-cx,fy=.15-cy,fz=-10.5,fl=M.hypot(fx,fy,fz)||1,F0=fx/fl,F1=fy/fl,F2=fz/fl,rl=M.hypot(-F2,F0)||1;
    const R0=-F2/rl,R2=F0/rl,V0=-R2*F1,V1=R2*F0-R0*F2,V2=R0*F1,f=h/(2*TAN),hw=w/2,hh=h/2;
    const pr=(x,y,z)=>{
      const dx=x*co+z*si-cx,dy=y-cy,dz=-x*si+z*co-9.5,cz=dx*F0+dy*F1+dz*F2;
      if(cz<=.15)return 0;const k=f/cz;
      return[hw+(dx*R0+dz*R2)*k,hh-(dx*V0+dy*V1+dz*V2)*k,k];
    };
    const path=(n,fn)=>{g.beginPath();for(let i=0;i<=n;i++){const p=fn(i);if(p)i?g.lineTo(p[0],p[1]):g.moveTo(p[0],p[1]);}g.stroke();};
    g.setTransform(dpr,0,0,dpr,0,0);g.clearRect(0,0,w,h);
    g.lineWidth=1;g.globalAlpha=.55;
    for(let i=0;i<=26;i++){
      const v=-11+22*i/26;g.strokeStyle=i===13?"#26262f":"#181820";
      path(1,j=>pr(j?11:-11,-2.2,v));path(1,j=>pr(v,-2.2,j?11:-11));
    }
    curves.forEach(k=>{
      const col=k.red?RED:GRN;
      g.strokeStyle=col;g.globalAlpha=k.red?.34:.22;
      path(24,s=>pr(...qPt(k,s/24)));
      const pp=pr(...qPt(k,redM?k.off%1:(t*k.spd+k.off)%1));
      if(pp){g.fillStyle=col;g.globalAlpha=.85;g.beginPath();g.arc(pp[0],pp[1],M.max(1.5,.055*pp[2]),0,TAU);g.fill();}
    });
    const core=pts[10],prog=redM?0:(t*.65)%1.9,rs=1+prog,ra=M.max(0,.38*(1-prog/1.9));
    if(ra>.01){
      const rM=.235*rs,cp=pr(...core);
      g.strokeStyle=RED;g.globalAlpha=ra;g.lineWidth=cp?M.max(1,.03*rs*cp[2]):1.2;
      path(32,i=>pr(core[0]+M.cos(i*TAU/32)*rM,core[1],core[2]+M.sin(i*TAU/32)*rM));
    }
    pts.forEach((pt,i)=>{
      const p=pr(...pt);if(!p)return;
      const red=i===4||i===5||i===6||i===10,r=M.max(2,(i===10?.12325:.085)*p[2]);
      g.fillStyle=red?RED:GRN;g.globalAlpha=red?.88:.78;
      g.beginPath();g.moveTo(p[0],p[1]-r);g.lineTo(p[0]+r,p[1]);g.lineTo(p[0],p[1]+r);g.lineTo(p[0]-r,p[1]);g.fill();
    });
    g.globalAlpha=1;
  }

  const active=()=>vis&&!D.hidden&&!rm();
  const stop=()=>{if(raf){cancelAnimationFrame(raf);raf=0;}};
  const tick=now=>{raf=0;if(!active())return;draw((now-t0)/1e3);if(active())raf=rAF(tick);};
  const start=()=>{if(rm())draw(0);else if(!raf&&active())raf=rAF(tick);};
  const resize=()=>{w=M.max(1,el.clientWidth);h=M.max(1,el.clientHeight);dpr=M.min(W.devicePixelRatio||1,2);c.width=M.round(w*dpr);c.height=M.round(h*dpr);if(rm())draw(0);};
  on(W,"pointermove",e=>{tx=(e.clientX/M.max(1,W.innerWidth)-.5)*.6;ty=(e.clientY/M.max(1,W.innerHeight)-.5)*.35;},{passive:true});
  W.IntersectionObserver&&new IntersectionObserver(es=>{vis=es[0].isIntersecting;vis?start():stop();},{threshold:.02}).observe(el);
  W.ResizeObserver&&new ResizeObserver(resize).observe(el);
  on(D,"visibilitychange",()=>D.hidden?stop():start());
  resize();draw(0);start();
}

function initCap3D(){
  if(!$("pareto-3d-stage"))return;
  const btns=qa(D,"[data-cap-view]"),v2=$("cap-view-2d"),v3=$("cap-view-3d"),xa=$("xaxis-tabs");
  let cap,busy,cur="2d";
  on($("btn-cap3d-reset"),"click",()=>cap?.reset());
  const sync=()=>cur==="3d"?rAF(()=>{cap.resize();cap.resume?.();}):cap.pause?.();
  async function mount(){
    if(cap||busy)return;busy=1;
    try{
      cap=(await loadThree()).initCapabilitySpace3D("pareto-3d-stage");
      W.SPOF_CAP_3D=cap;if(!cap)return;
      const d=W.__SPOF_LATEST_CAP_DATA__;if(d)cap.setData(d.models,d.baselines,d.split);
      sync();
    }finally{busy=0;}
  }
  btns.forEach(btn=>on(btn,"click",()=>{
    cur=btn.dataset.capView;btns.forEach(b=>b.classList.toggle("active",b===btn));
    if(v2)v2.style.display=cur==="2d"?"":"none";
    if(v3)v3.style.display=cur==="3d"?"":"none";
    if(xa)xa.style.display=cur==="2d"?"":"none";
    cur==="3d"?(cap?sync():mount()):cap?.pause?.();
  }));
}

function initExplorers(){
  qa(D,"[data-spof-3d-explorer]").forEach(card=>{
    const stage=card.querySelector(".three-stage");if(!stage)return;
    const tabs=qa(card,"[data-3d-mode]");
    let ctrl,busy,pM,pO,pR,io;
    async function mount(){
      if(ctrl||busy)return;busy=1;io?.disconnect();io=0;
      try{
        const m0=pM||stage.dataset.initialMode||"d3";
        ctrl=(await loadThree()).initSupplyChain3D(stage.id,{initialMode:m0,onModeChange:m=>tabs.forEach(b=>b.classList.toggle("active",b.dataset["3dMode"]===m))});
        if(!ctrl)return;
        if(pM&&pM!==m0)ctrl.setMode(pM);if(pO)ctrl.triggerOutage();if(pR)ctrl.resetCamera();
        pM=pO=pR=0;
      }finally{busy=0;}
    }
    tabs.forEach(b=>on(b,"click",()=>{const m=b.dataset["3dMode"];ctrl?ctrl.setMode(m):(pM=m,tabs.forEach(x=>x.classList.toggle("active",x===b)),mount());}));
    on(card.querySelector("[data-3d-outage]"),"click",()=>ctrl?ctrl.triggerOutage():(pO=1,mount()));
    on(card.querySelector("[data-3d-reset]"),"click",()=>ctrl?ctrl.resetCamera():(pR=1,mount()));
    if(W.IntersectionObserver){io=new IntersectionObserver(es=>{if(es.some(e=>e.isIntersecting))mount();},{rootMargin:"200px"});io.observe(card);}else mount();
  });
}

const boot=()=>{initHero("hero-three-bg");initExplorers();initCap3D();};
D.readyState==="loading"?on(W,"DOMContentLoaded",boot,{once:true}):boot();
