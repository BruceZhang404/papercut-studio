/* ===== 可选：原生团花 · 模型手绘花边（同事方案的可选整合版；默认关闭） ===== */
const T2I_RINGS={zhi:{desc:'缠枝牡丹、梅花与卷草纹',kind:'花卉'},lotus:{desc:'缠枝莲花、牡丹与卷草纹',kind:'花卉'},chrys:{desc:'菊花、枝叶与卷草纹',kind:'花卉'},geo:{desc:'回纹与连珠纹',kind:'纹样'}};
const T2I_STYLES={'传统民俗 · 细腻繁花':'传统民俗风格，细腻繁花刀法','北方剪纸 · 粗犷朴拙':'北方剪纸风格，粗犷朴拙刀法','现代极简 · 大块留白':'现代极简风格，大块留白'};
const T2I_THEMES=[
 {name:'双鲤绕莲',desc:'两条锦鲤围绕一朵盛开的莲花首尾相逐',sym:'rot',ring:'lotus',shape:'圆形团花'},
 {name:'喜鹊登梅',desc:'两只喜鹊落在弯曲的梅枝上相对而望，梅花盛开，枝条从两侧向中间合拢',sym:'lr',ring:'zhi',shape:'圆形团花'},
 {name:'双兔望月',desc:'两只玉兔蹲坐在桂花树下抬头望月，左右各一只，桂花枝叶对称舒展',sym:'lr',ring:'zhi',shape:'圆形团花'},
 {name:'双鹤朝阳',desc:'两只仙鹤相对而立、展翅引颈，松枝与祥云左右对称',sym:'lr',ring:'zhi',shape:'圆形团花'},
 {name:'鸳鸯戏莲',desc:'两只鸳鸯在盛开的荷花与莲叶间相对游动，水波向两侧展开',sym:'lr',ring:'lotus',shape:'圆形团花'},
 {name:'对蝶恋花',desc:'两只蝴蝶围绕盛开的牡丹翩翩起舞，花枝左右对称',sym:'lr',ring:'zhi',shape:'圆形团花'},
 {name:'锦鲤倒影',desc:'一尾锦鲤跃出水面，浪花与倒影上下对称，莲花点缀',sym:'tb',ring:'lotus',shape:'圆形团花'},
 {name:'灯彩迎春',desc:'两盏红灯笼上下对称悬挂，流苏与祥云纹样相映成趣',sym:'tb',ring:'geo',shape:'圆形团花'},
 {name:'龙凤呈祥',desc:'一龙一凤围绕一颗火珠首尾盘旋，龙与凤呈中心对称',sym:'c180',ring:'zhi',shape:'圆形团花'},
 {name:'双狮戏球',desc:'两只醒狮围绕绣球一上一下相对嬉戏',sym:'c180',ring:'zhi',shape:'圆形团花'},
 {name:'八角莲花',desc:'八朵莲花围绕中心均匀排列，花叶相间，层层展开',sym:'rot',ring:'lotus',shape:'圆形团花'},
 {name:'四季花卉',desc:'梅、兰、竹、菊四组花卉绕圆心均匀分布，枝叶首尾相接',sym:'rot',ring:'zhi',shape:'圆形团花'},
 {name:'雪花寒梅',desc:'六组雪花与梅花纹样绕圆心均匀放射排列',sym:'rot',ring:'zhi',shape:'圆形团花'},
 {name:'月下玉兔',desc:'月下玉兔与桂花，流云穿过圆月',sym:'none',ring:'zhi',shape:'圆形团花'},
 {name:'凤凰展翅',desc:'凤凰展翅，尾羽化作缠枝牡丹',sym:'none',ring:'zhi',shape:'圆形团花'},
 {name:'江南花窗猫',desc:'一只猫坐在江南水乡的花窗前，远处小桥流水',sym:'none',ring:'zhi',shape:'方形窗花'}
];
const T2I_TESTED=['双鲤绕莲','喜鹊登梅','月下玉兔','江南花窗猫'];
let t2iApplyingTheme=false, t2iPrevMode='free', t2iSavedFreeIdea='';
function t2iMode(){return $('t2iMode').value==='native'}
function t2iClause(sym,center){return sym==='lr'?'主体沿竖直中轴左右对称，形态完整饱满':sym==='tb'?'主体沿水平中轴上下对称，形态完整饱满':sym==='c180'?'主体绕'+center+'呈中心对称（旋转 180° 后重合），形态完整饱满':sym==='rot'?'主体绕'+center+'呈旋转对称，形态完整饱满':'主体形态完整饱满'}
function t2iNativePrompt(){
 let desc=$('idea').value.trim().replace(/[。．.]+$/,''),shape=$('t2iShape').value,sym=$('t2iSym').value,ring=T2I_RINGS[$('t2iRing').value]||T2I_RINGS.zhi,style=$('styleChoice').value
 let tail=(T2I_STYLES[style]||style)+'，平面剪影，锐利清晰，无渐变无阴影，无文字。',conn='所有红纸与线条彼此连接成一体，无孤立碎片，无断裂。'
 if(shape==='圆形团花')return '中国传统单色剪纸团花作品，纯白背景，纯红色剪纸。整体为正圆形团花：最外圈是由'+ring.desc+'组成的完整圆形花边，'+ring.kind+'首尾相连围成一圈闭合圆环；花边内是一圈镂空圆环，正中圆形开光内是主体：'+desc+'。'+t2iClause(sym,'圆心')+'；'+conn+tail
 if(shape==='方形窗花')return '中国传统单色剪纸窗花作品，纯白背景，纯红色剪纸。整体为正方形窗花：最外圈是由'+ring.desc+'组成的完整方形边框，'+ring.kind+'首尾相连围成一圈闭合边框；边框内是一圈镂空边线，正中方形开光内是主体：'+desc+'。'+t2iClause(sym,'画面中心')+'；'+conn+tail
 return '中国传统单色剪纸艺术作品，纯白背景，纯红色剪纸。画面主体：'+desc+'。'+t2iClause(sym,'画面中心')+'；'+conn+'四周留白，精美镂空，'+tail
}
function t2iPreview(){let p=$('t2iPromptPreview');if(p)p.textContent=t2iNativePrompt()}
function t2iApplyTheme(idx){
 const t=T2I_THEMES[idx];if(!t)return;
 t2iApplyingTheme=true;
 try{
  $('idea').value=t.desc;$('t2iTheme').value=String(idx);$('t2iShape').value=t.shape;$('t2iSym').value=t.sym;$('t2iRing').value=t.ring;
 }finally{t2iApplyingTheme=false}
 t2iPreview();
}
function t2iInit(){
 let sel=$('t2iTheme');if(!sel)return;
 sel.replaceChildren(new Option('自定义描述',''));
 let g1=document.createElement('optgroup');g1.label='已实测模板（推荐）';let g2=document.createElement('optgroup');g2.label='其它对称预设（待逐一验证）';
 T2I_THEMES.forEach((t,i)=>{let o=new Option(T2I_TESTED.includes(t.name)?t.name+' · 已验证':t.name+' · 待验证',String(i));(T2I_TESTED.includes(t.name)?g1:g2).append(o)});
 sel.append(g1,g2);sel.value='';
 sel.addEventListener('change',()=>{if(sel.value==='')return;t2iApplyTheme(Number(sel.value));});
 $('t2iRandom').addEventListener('click',()=>{let cur=+sel.value;let idx=Math.floor(Math.random()*T2I_THEMES.length);if(!Number.isFinite(cur)||idx===cur)idx=(idx+1)%T2I_THEMES.length;t2iApplyTheme(idx);});
 $('idea').addEventListener('input',()=>{if(t2iApplyingTheme||!t2iMode())return;sel.value='';t2iPreview();});
 ['t2iShape','t2iSym','t2iRing','styleChoice'].forEach(id=>$(id).addEventListener('change',()=>{if(t2iApplyingTheme||!t2iMode())return;sel.value='';t2iPreview();}));
 $('t2iMode').addEventListener('change',updateT2iMode);
 updateT2iMode();
}
function updateT2iMode(){
 let nat=t2iMode();
 if(nat&&t2iPrevMode!=='native'){
  t2iSavedFreeIdea=$('idea').value;
  if(!$('idea').value.trim()){t2iApplyTheme(0)}else{$('t2iTheme').value='';t2iPreview()}
 }else if(!nat&&t2iPrevMode==='native'){
  if(t2iSavedFreeIdea!==null)$('idea').value=t2iSavedFreeIdea;
 }
 t2iPrevMode=nat?'native':'free';
 $('t2iNative').hidden=!nat;$('freeShapeBox').hidden=nat;$('tradFinishBox').hidden=nat;$('freeRandomRow').hidden=nat;
 $('t2iCheck').hidden=true;
 $('msg').textContent=nat?'原生团花模式（可选实验功能）：对称/连通为模型倾向，不保证精确；复杂叙事请切回默认模式。':'';
 if(nat)t2iPreview();
}

/* ---- 生成后检测（移植同事思路并修正：方框专用指标、灰底/投影提示、不输出未证实的阳/阴刻建议） ---- */
let t2iScanCv=null,t2iScanCx=null;
function t2iScan(){if(!t2iScanCv){t2iScanCv=document.createElement('canvas');t2iScanCv.width=t2iScanCv.height=512;t2iScanCx=t2iScanCv.getContext('2d',{willReadFrequently:true})}return t2iScanCx}
function t2iAnalyze(data,S){
 let L=S*S,mask=new Uint8Array(L),red=[];
 let neutral=0;
 for(let i=0,k=0;i<L;i++,k+=4){
  let r=data[k],g=data[k+1],b=data[k+2];
  if(r-Math.max(g,b)>40){mask[i]=1;red.push(i)}
  let mx=Math.max(r,g,b),mn=Math.min(r,g,b);if(mx-mn<20&&mx<245)neutral++;
 }
 if(red.length<20)return {empty:true};
 let cx=(S-1)/2,cy=(S-1)/2,rr=new Float32Array(L);
 for(let y=0;y<S;y++)for(let x=0;x<S;x++)rr[y*S+x]=Math.hypot(x-cx,y-cy);
 let d=new Float32Array(red.length);for(let j=0;j<red.length;j++)d[j]=rr[red[j]];
 d.sort();let p=(d.length-1)*0.995,pl=Math.floor(p),ph=Math.ceil(p),R=d[pl]+(d[ph]-d[pl])*(p-pl);if(!(R>0))R=1;
 let u=R/20,binAll=new Int32Array(20),binRed=new Int32Array(20),oAll=0,oRed=0,outAll=0,outRed=0,angHit=new Uint8Array(72),lim=0.55*R;
 for(let y=0;y<S;y++)for(let x=0;x<S;x++){
  let i=y*S+x,r=rr[i],m=mask[i];
  if(r<R){let b=Math.floor(r/u);if(b>=0&&b<20){binAll[b]++;if(m)binRed[b]++}}
  if(r>=0.75*R&&r<0.95*R){oAll++;if(m)oRed++}
  if(r>=1.05*R){outAll++;if(m)outRed++}
  if(m&&r>=0.8*R&&r<0.95*R){let a=Math.atan2(y-cy,x-cx),s=Math.floor((a+Math.PI)/(2*Math.PI)*72);angHit[(Math.min(71,Math.max(0,s)))%72]=1}
 }
 let prof=[];for(let b=0;b<20;b++)prof.push(binAll[b]?binRed[b]/binAll[b]:0);
 let valley=Math.min(...prof.slice(7,12)),outer=oAll?oRed/oAll:0,vd=Math.max(0,1-valley/Math.max(outer,1e-6));
 let ang_cov=angHit.reduce((a,b)=>a+b,0)/72,outside=outAll?outRed/outAll:0;
 function iouP(map,inner){
  let inter=0,uni=0;
  for(let y=0;y<S;y++)for(let x=0;x<S;x++){
   let i=y*S+x;if(inner&&rr[i]>=lim)continue;
   let j=map(x,y),a=mask[i],b=mask[j];
   if(inner&&rr[j]>=lim)b=0;
   if(a&&b)inter++;if(a||b)uni++;
  }
  return inter/Math.max(1,uni);
 }
 let lr=iouP((x,y)=>y*S+S-1-x),tb=iouP((x,y)=>(S-1-y)*S+x),r180=iouP((x,y)=>(S-1-y)*S+S-1-x),r90=iouP((x,y)=>x*S+S-1-y);
 let lr_in=iouP((x,y)=>y*S+S-1-x,1),tb_in=iouP((x,y)=>(S-1-y)*S+x,1),r180_in=iouP((x,y)=>(S-1-y)*S+S-1-x,1),r90_in=iouP((x,y)=>x*S+S-1-y,1);
 function rotIou(k,inner){
  let ang=2*Math.PI/k,co=Math.cos(ang),si=Math.sin(ang),inter=0,uni=0;
  for(let y=0;y<S;y++)for(let x=0;x<S;x++){
   let i=y*S+x;if(inner&&rr[i]>=lim)continue;
   let dx=x-cx,dy=y-cy,sx=cx+dx*co+dy*si,sy=cy-dx*si+dy*co,v=0;
   if(sx>=0&&sy>=0&&sx<=S-1&&sy<=S-1){
    let x0=Math.floor(sx),y0=Math.floor(sy),x1=Math.min(S-1,x0+1),y1=Math.min(S-1,y0+1),fx=sx-x0,fy=sy-y0;
    let v00=mask[y0*S+x0],v10=mask[y0*S+x1],v01=mask[y1*S+x0],v11=mask[y1*S+x1];
    if(inner){if(rr[y0*S+x0]>=lim)v00=0;if(rr[y0*S+x1]>=lim)v10=0;if(rr[y1*S+x0]>=lim)v01=0;if(rr[y1*S+x1]>=lim)v11=0}
    v=(1-fx)*(1-fy)*v00+fx*(1-fy)*v10+(1-fx)*fy*v01+fx*fy*v11;
   }
   let a=inner?(mask[i]&&rr[i]<lim?1:0):mask[i],b=v>0.5?1:0;
   if(a&&b)inter++;if(a||b)uni++;
  }
  return inter/Math.max(1,uni);
 }
 let best_k=2,best_k_iou=r180,best_k_in=2,best_k_in_iou=r180_in;
 for(let k of [3,4,5,6,8]){let s=rotIou(k,0);if(s>best_k_iou){best_k=k;best_k_iou=s}let si=rotIou(k,1);if(si>best_k_in_iou){best_k_in=k;best_k_in_iou=si}}
 let lab=new Int32Array(L),st=new Int32Array(L),sizes=[],cur=0;
 for(let i=0;i<L;i++)if(mask[i]&&!lab[i]){
  cur++;let sp=0;st[sp++]=i;lab[i]=cur;let area=0;
  while(sp){let q=st[--sp];area++;let x=q%S,y=(q/S)|0;
   for(let dy=-1;dy<=1;dy++)for(let dx=-1;dx<=1;dx++){if(!dx&&!dy)continue;let nx=x+dx,ny=y+dy;if(nx<0||ny<0||nx>=S||ny>=S)continue;let ni=ny*S+nx;if(mask[ni]&&!lab[ni]){lab[ni]=cur;st[sp++]=ni}}
  }
  sizes.push(area);
 }
 sizes.sort((a,b)=>b-a);let sig=sizes.filter(v=>v>=15),n_comp=sig.length,largest_share=n_comp?sig[0]/red.length:0;
 // 方形框指标：从红掩膜 bbox 向内逐圈统计环带密度（外框实红→紧邻白/空隙→内窗）
 let sqOuter=0,sqValley=0,sqDepth=0;
 let x0=S,y0=S,x1=-1,y1=-1;for(let i of red){let x=i%S,y=(i/S)|0;if(x<x0)x0=x;if(x>x1)x1=x;if(y<y0)y0=y;if(y>y1)y1=y}
 if(x1>=x0&&y1>=y0){let bw=x1-x0+1,bh=y1-y0+1;if(Math.min(bw,bh)/Math.max(bw,bh)>=0.72&&Math.min(bw,bh)>=80){let dens=[];for(let i=0;i<12;i++){let a=4*i,xa=x0+a,xb=x1-a,ya=y0+a,yb=y1-a;if(xb<=xa+4||yb<=ya+4)break;let tot=0,hit=0;for(let y=ya;y<=yb;y++)for(let x=xa;x<=xb;x++){if(x>=xa+4&&x<=xb-4&&y>=ya+4&&y<=yb-4)continue;tot++;if(mask[y*S+x])hit++}dens.push(tot?hit/tot:0)}if(dens.length>=10){sqOuter=dens.slice(0,5).reduce((a,b)=>a+b,0)/5;sqValley=Math.min(...dens.slice(5,10));if(sqOuter>=0.35)sqDepth=Math.max(0,1-sqValley/Math.max(sqOuter,1e-6))}}}
 return {empty:false,coverage:red.length/L,valley_depth:vd,outer_density:outer,ang_cov,outside_red:outside,lr,tb,r180,r90,lr_in,tb_in,r180_in,r90_in,best_k,best_k_iou,best_k_in,best_k_in_iou,n_comp,largest_share,top3:sig.slice(0,3).join('/'),square_outer:sqOuter,square_valley:sqValley,square_frame_depth:sqDepth,neutral_ratio:neutral/L};
}
function t2iAnalyzeBlob(blob){return new Promise((res,rej)=>{let im=new Image(),u=URL.createObjectURL(blob);im.onload=()=>{try{let cx=t2iScan();cx.fillStyle='#fff';cx.fillRect(0,0,512,512);cx.drawImage(im,0,0,512,512);res(t2iAnalyze(cx.getImageData(0,0,512,512).data,512))}catch(e){rej(e)}finally{URL.revokeObjectURL(u)}};im.onerror=()=>{URL.revokeObjectURL(u);rej(Error('decode'))};im.src=u})}
function t2iNativeSym(a){
 let arr=[{label:'左右对称',short:'左右',inner:a.lr_in,whole:a.lr},{label:'上下对称',short:'上下',inner:a.tb_in,whole:a.tb},{label:'中心对称（180°）',short:'中心',inner:a.r180_in,whole:a.r180},{label:'四折旋转（90°）',short:'四折',inner:a.r90_in,whole:a.r90}];
 if(a.best_k>=3&&a.best_k!==4)arr.push({label:a.best_k+' 折旋转',short:a.best_k+'折',inner:a.best_k_in_iou,whole:a.best_k_iou});
 let b=arr[0];for(let it of arr)if(it.inner>b.inner)b=it;return b;
}
function t2iFrameOk(a,shape){if(shape==='圆形团花')return a.valley_depth>=0.52;if(shape==='方形窗花')return a.square_outer>=0.35&&a.square_frame_depth>=0.45;return null}
function t2iNativeReport(a,shape){
 let sp=t2iNativeSym(a),out=[];
 if(shape==='圆形团花')out.push('<div><b>型制</b>：'+(t2iFrameOk(a,shape)?'<span class="t2i-ok">✓ 双环团花倾向</span>':'<span class="t2i-bad">⚠ 内外圈分隔不明显</span>')+'（径向白环深度 '+a.valley_depth.toFixed(2)+'；估算值）</div>');
 else if(shape==='方形窗花')out.push('<div><b>型制</b>：'+(t2iFrameOk(a,shape)?'<span class="t2i-ok">✓ 方形外框+内框倾向</span>':'<span class="t2i-bad">⚠ 方形边框/分隔不明显</span>')+'（方框分离度 '+a.square_frame_depth.toFixed(2)+'，外框密度 '+a.square_outer.toFixed(2)+'；估算值）</div>');
 else out.push('<div><b>型制</b>：自由构图（不做双环判定）</div>');
 out.push('<div><b>对称</b>：<span class="t2i-mid">近似倾向</span> · 最接近 '+sp.label+'，主体 IoU '+sp.inner.toFixed(2)+'（整幅 '+sp.whole.toFixed(2)+'）</div>');
 let c;
 if(a.n_comp<=1)c='<span class="t2i-ok">✓ 单连通</span>';
 else if(a.largest_share>=0.99)c='<span class="t2i-mid">基本单连通（最大片 '+Math.round(a.largest_share*100)+'%，另有 '+(a.n_comp-1)+' 处小片）</span>；可载入画布后自动补桥';
 else c='<span class="t2i-bad">多片断开（'+a.n_comp+' 片，最大片 '+Math.round(a.largest_share*100)+'%）</span>；可载入画布后自动补桥';
 out.push('<div><b>连通</b>：'+c+'</div>');
 out.push('<div><b>背景</b>：'+(a.neutral_ratio>0.015?'<span class="t2i-bad">⚠ 灰底/投影偏多（中性灰影像素 '+(a.neutral_ratio*100).toFixed(1)+'%）</span>':'<span class="t2i-ok">✓ 背景较干净（中性灰影像素 '+(a.neutral_ratio*100).toFixed(1)+'%）</span>')+'</div>');
 out.push('<div style="color:#9a8372;font-size:11px;margin-top:2px">估算指标，不识别元素数量或折痕伪影；叙事/精确计数请用默认模式。</div>');
 return out.join('');
}
function t2iNativeShort(a,shape){
 let sp=t2iNativeSym(a),s=[],ok=t2iFrameOk(a,shape);
 if(shape==='圆形团花')s.push(ok?'双环✓':'双环弱');
 else if(shape==='方形窗花')s.push(ok?'方框✓':'方框弱');
 s.push(sp.short+'≈'+sp.inner.toFixed(2));
 s.push(a.n_comp<=1?'单片':a.largest_share>=0.99?'基本单片':a.n_comp+'片');
 if(a.neutral_ratio>0.015)s.push('灰影');
 return s.join(' · ');
}
function t2iNativeScore(a,shape){let s=0,ok=t2iFrameOk(a,shape);if(ok)s+=2;s+=a.n_comp<=1?1.5:(a.largest_share>=0.99?0.8:0);s+=t2iNativeSym(a).inner;if(a.neutral_ratio>0.015)s-=0.5;return s}
t2iInit();
window.__t2iNative={mode:()=>$('t2iMode').value,setMode:v=>{$('t2iMode').value=v;updateT2iMode()},prompt:()=>t2iNativePrompt(),applyTheme:i=>t2iApplyTheme(i),analyze:t2iAnalyze,analyzeBlob:t2iAnalyzeBlob,report:t2iNativeReport,short:t2iNativeShort,score:t2iNativeScore,sym:t2iNativeSym};
