"use strict";

const $ = id => document.getElementById(id);
const full = document.documentElement.dataset.local === "true";
const icons = {
 pulse:"M2 12h5l3-9 4 18 3-9h5",
 chart:"M4 3v17h17M9 15V9m5 6V5m5 10v-4",
 lab:"M9 3h6m-5 0v7L4 19q-1 2 2 2h12q3 0 2-2l-6-9V3M8 14h8",
 db:"M4 6a8 3 0 1 0 16 0 8 3 0 1 0-16 0v12a8 3 0 0 0 16 0V6M4 12a8 3 0 0 0 16 0",
 chevron:"m6 9 6 6 6-6",
 help:"M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M9.3 9a2.8 2.8 0 1 1 4 2.5q-1.3.7-1.3 2M12 17h.01",
 moon:"M20.7 14.5A9 9 0 0 1 9.5 3.3a9 9 0 1 0 11.2 11.2Z",
 sun:"M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.3 1.3m11.4 11.4L19 19M5 19l1.3-1.3M18 6l1-1",
 download:"M12 3v12m-5-5 5 5 5-5M4 15v4q0 2 2 2h12q2 0 2-2v-4",
 run:"M17 4a1.7 1.7 0 1 1-3.4 0 1.7 1.7 0 1 1 3.4 0M5 10l3-3 5 1 3 4h4M13 8l-3 6 5 2 1 5M10 14l-3 5-4 1",
 person:"M16 8a4 4 0 1 1-8 0 4 4 0 1 1 8 0M5 21v-2a5 5 0 0 1 5-5h4a5 5 0 0 1 5 5v2",
 layers:"m3 7 9-4 9 4-9 4-9-4Zm0 5 9 4 9-4M3 17l9 4 9-4",
 cube:"M12 2 3.5 7v10l8.5 5 8.5-5V7L12 2Zm0 10L3.5 7M12 12l8.5-5M12 12v10",
 scan:"M3 9V5a2 2 0 0 1 2-2h4m6 0h4a2 2 0 0 1 2 2v4m0 6v4a2 2 0 0 1-2 2h-4m-6 0H5a2 2 0 0 1-2-2v-4M7 12h10",
 pointer:"m4 4 16 7-7 2-2 7L4 4Zm9 9 6 6",
 expand:"M4 9V4h5m6 0h5v5m0 6v5h-5m-6 0H4v-5",
 x:"M6 6l12 12M18 6 6 18",
 play:"M7 4v16l13-8Z", pause:"M6 5h4v14H6ZM14 5h4v14h-4Z",
 reset:"M4 4v6h6M4 10a8.5 8.5 0 1 1 1 7",
 wave:"M2 12q5-17 10 0t10 0",
 peak:"M2 19 9 5l4 9 3-5 6 10",
 target:"M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0M12 12h.1",
 bars:"M3 10v4m4-9v14m5-17v20m5-15v10m4-7v4",
};
const icon = name => `<svg aria-hidden="true" width="19" height="19" viewBox="0 0 24 24" fill="${['play','pause'].includes(name)?'currentColor':'none'}" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round"><path d="${icons[name]}"/></svg>`;
document.querySelectorAll("[data-i]").forEach(el=>el.insertAdjacentHTML("afterbegin",icon(el.dataset.i)));

const decimal = (n,d=2) => Number(n).toLocaleString("fr-FR",{minimumFractionDigits:d,maximumFractionDigits:d});
const percent = (n,d=2) => decimal(n*100,d)+" %";
const pad = n => String(n).padStart(2,"0");
const mean = a => a.reduce((sum,x)=>sum+x,0)/a.length;
const colors = ["var(--green)","var(--blue)","var(--orange)","#9466dc"];
const sensors = ["m/s²","rad/s","u.a."];
const positions = [
 ["Torse",50,21,62],["Bras droit",29,29,21],["Bras gauche",71,29,21],
 ["Jambe droite",37,72,34],["Jambe gauche",63,72,34],
];
const models = {knn:"k-NN",extra_trees:"Extra Trees",tree:"Arbre de décision",nested:"Sélection imbriquée",all:"Catalogue complet",temporal:"Temps seul",frequency:"Fréquence seule",derived:"Signaux dérivés",raw:"Axes seuls",random_forest:"Forêt aléatoire",svm:"SVM",logistic:"Régression logistique"};
const categories = {benchmark:"Classifieurs",reference:"Référence",family:"Familles de variables",selection:"Sélection de variables",reduction:"Réduction de dimension",placement:"Placements des IMU",nested:"Validation imbriquée"};
const scenarioName = item => models[item.name] || (item.category==="placement"?
 item.name.split("+").map(code=>positions[DATA.imus.indexOf(code)][0]).join(" + "):
 item.name.replace("_"," · ").toUpperCase());
const duration = DATA.seconds;
const n = duration * DATA.fs;
const state = {imu:0,visible:[true,true,true],spectrum:false,t:2,playing:false};
let sample, raw, series, spectra, plot, frame, last, requestId=0, currentPage;
const options = (id,entries,selected) => {
 $(id).replaceChildren(...entries.map(([value,text])=>new Option(text,value)));
 if(selected!==undefined) $(id).value=selected;
};
// La carte entière ouvre la liste, y compris le chevron décoratif.
document.querySelectorAll(".field").forEach(label=>{
 const select=label.querySelector("select");
 label.onclick=e=>{
   if(e.target===select || select.disabled || !select.showPicker)return;
   e.preventDefault();
   select.focus();
   select.showPicker();
 };
});
const range = count => Array.from({length:count},(_,i)=>i+1);
options("activity",DATA.labels.map((name,i)=>[i+1,name]),10);
options("subject",range(DATA.subjects).map(i=>[i,"Sujet "+pad(i)]),DATA.held);
options("segment",(full?range(DATA.segments):[DATA.segment]).map(i=>[i,"S"+pad(i)+" / "+DATA.segments]),DATA.segment);
$("segment").disabled=!full;
options("scenario",DATA.summary.map(s=>[s.name,scenarioName(s)]),"nested");
options("fold",[[0,"Tous les sujets"],...range(DATA.subjects).map(i=>[i,"Sujet "+pad(i)])]);
options("family",[["all","Toutes les familles"],...Object.entries(categories).filter(([key])=>DATA.summary.some(s=>s.category===key))]);

function modal(title,body) {
 $("modalTitle").textContent=title;
 $("message").innerHTML=body;
 $("modal").showModal();
}
$("close").onclick=()=>$("modal").close();
$("dataset").onclick=()=>modal("Daily and Sports Activities",`<p><strong>DSADS · UCI 256</strong><br>8 personnes, 19 activités, 60 segments de 5 secondes par personne et par activité. Chaque centrale inertielle (IMU) mesure 3 axes sur 3 capteurs.</p><p>${full?"Les 9 120 segments sont accessibles depuis l’archive locale.":"Cette version hors ligne contient le segment "+DATA.segment+" pour les 152 couples sujet–activité. Lancez <code>python observation.py</code> pour parcourir les 9 120 segments."}</p><p>Les résultats de validation couvrent le jeu complet dans les deux modes.</p>`);
$("help").onclick=()=>modal("Guide de lecture",`<p><strong>Observation</strong><br>Choisissez une activité et cliquez sur un point du corps. Masquez un axe avec sa légende. Déplacez le curseur ou utilisez la barre d’espace pour lire le signal enregistré.</p><p>Les indicateurs décrivent la norme des trois axes bruts, y compris les axes masqués. Le spectre présente la puissance par fréquence après centrage. Le magnétomètre est affiché en unités arbitraires.</p><p><strong>Performances</strong><br>Chaque sujet est testé une fois après apprentissage sur les sept autres. La sélection imbriquée choisit le modèle sur les seuls sujets d’apprentissage.</p><p><strong>Expériences</strong><br>Comparez les scénarios puis ouvrez une ligne pour consulter les erreurs.</p>`);
$("theme").innerHTML=icon("moon");
$("theme").onclick=()=>{
 const dark=document.documentElement.classList.toggle("dark");
 $("theme").innerHTML=icon(dark?"sun":"moon");
};
function choosePage(){
 pause();
 const key=location.hash.slice(1);
 currentPage=["performances","experiences"].includes(key)?key:"observation";
 document.querySelectorAll("main section").forEach(section=>section.hidden=section.id!==currentPage);
 document.querySelectorAll("nav a").forEach(a=>a.classList.toggle("active",a.hash==="#"+currentPage));
 const titles={observation:"Observation des signaux",performances:"Performances par activité",experiences:"Expériences"};
 $("page").textContent=titles[currentPage];
 document.title=titles[currentPage]+" · KinéLab";
 $("intro").innerHTML=currentPage==="observation"?
 `<b>Données DSADS</b><em></em>${DATA.fs} Hz<em></em>${n} échantillons<em></em>${duration} secondes`:
 "Validation LOSO · 8 sujets · 19 activités · 9 120 segments";
 $("status").textContent=full?"Archive locale · 9 120 segments":"Mode hors ligne · 152 segments intégrés";
 if(currentPage==="performances")performanceView();
 if(currentPage==="experiences")experimentView();
 if(currentPage==="observation" && raw)renderSignal();
 window.scrollTo(0,0);
}
window.onhashchange=choosePage;
document.querySelectorAll("nav a, .brand").forEach(a=>a.addEventListener("click",e=>{
 e.preventDefault();
 history.replaceState(null,"",a.hash);
 choosePage();
}));

async function loadSample(){
 pause();
 const id=++requestId;
 const [a,p,s]=["activity","subject","segment"].map(k=>+$(k).value);
 $("observation").setAttribute("aria-busy","true");
 $("export").disabled=true;
 try {
   const local=DATA.samples[(a-1)*DATA.subjects+p-1];
   let next=local;
   if(s!==DATA.segment){
     const response=await fetch(`/segment/${a}/${p}/${s}`);
     if(!response.ok) throw Error("Segment indisponible");
     next=await response.json();
   }
   if(id!==requestId)return;
   sample=next;
   raw=new Float32Array(Uint8Array.from(atob(sample.raw),c=>c.charCodeAt(0)).buffer);
   renderSignal();
 }catch(e){
   if(id!==requestId)return;
   $("segment").value=DATA.segment;
   loadSample();
   modal("Segment inaccessible","<p>Vérifiez le serveur local. Le segment de démonstration a été rétabli.</p>");
 }finally{
   if(id===requestId){
     $("observation").setAttribute("aria-busy","false");
     $("export").disabled=false;
   }
 }
}
["activity","subject","segment"].forEach(id=>$(id).onchange=loadSample);
$("sensor").onchange=renderSignal;
positions.forEach(([name,x,y,len],i)=>{
 const button=document.createElement("button");
 button.className="hot"+(x<50?" left":"");
 button.style.cssText=`left:${x}%;top:${y}%;--x:7px;--l:min(${len}px,calc(50cqw - ${Math.abs(x-50)*2/3}cqh - ${i===0?59:96}px))`;
 button.innerHTML=`<span class="pin"></span><span>${name}</span>`;
 button.onclick=()=>{state.imu=i;renderSignal()};
 $("points").append(button);
});

// La série comporte 125 mesures. Une DFT directe évite une dépendance côté navigateur.
function spectrum(values){
 const center=mean(values);
 return range(Math.floor(n/2)).map(k=>{
   let re=0, im=0;
   for(let j=0;j<n;j++){
     const angle=2*Math.PI*k*j/n;
     re+=(values[j]-center)*Math.cos(angle);
     im-=(values[j]-center)*Math.sin(angle);
   }
   return (2*k===n?1:2)*(re*re+im*im)/(n*n);
 });
}

function renderSignal(){
 if(!raw)return;
 const sensor=$("sensor").selectedIndex;
 const start=9*state.imu+3*sensor;
 series=[0,1,2].map(axis=>Array.from({length:n},(_,j)=>raw[j*DATA.channels.length+start+axis]));
 spectra=series.map(spectrum);
 [...$("points").children].forEach((b,i)=>b.setAttribute("aria-pressed",i===state.imu));
 $("chartTitle").innerHTML=`${$("sensor").selectedOptions[0].text}<small>${positions[state.imu][0]}</small>`;
 $("axes").innerHTML=["X","Y","Z"].map((a,i)=>`<button aria-pressed="${state.visible[i]}" style="--color:${colors[i]}"><i></i>Axe ${a}<b></b></button>`).join("");
 [...$("axes").children].forEach((button,i)=>button.onclick=()=>{
   if(state.visible[i] && state.visible.filter(Boolean).length===1)return;
   state.visible[i]=!state.visible[i];
   button.setAttribute("aria-pressed",state.visible[i]);
   draw();
 });
 showMetrics();
 draw();
}

function metric(title,value,unit,shape,color,visual=""){
 return `<article class="metric" style="--tone:${color}"><h3>${icon(shape)}${title}</h3><strong>${value} <small>${unit}</small></strong>${visual}</article>`;
}
function spark(values,bars=false){
 const min=bars?0:Math.min(...values), span=Math.max(...values)-min||1;
 const y=v=>32-29*(v-min)/span;
 const path=values.map((v,i)=>`${i?"L":"M"}${(100*i/(values.length-1)).toFixed(2)} ${y(v).toFixed(2)}`).join("");
 const marks=bars?values.map((v,i)=>`<rect x="${i*100/values.length}" y="${y(v)}" width="${75/values.length}" height="${33-y(v)}" rx=".7"/>`).join(""):
 `<path d="${path}L100 34H0Z" opacity=".09"/><path d="${path}" stroke="var(--tone)" stroke-width="1.7" stroke-linecap="round" fill="none"/>`;
 return `<svg class="mini" viewBox="-2 0 104 36" fill="var(--tone)" aria-hidden="true">${marks}</svg>`;
}
function showMetrics(){
 const norm=series[0].map((x,i)=>Math.hypot(x,series[1][i],series[2][i]));
 const power=spectrum(norm);
 const freq=Math.max(...power)>0?(1+power.indexOf(Math.max(...power)))/duration:0;
 const unit=sensors[$("sensor").selectedIndex];
 const top=sample.scores?sample.scores.map((v,i)=>[i,v]).sort((a,b)=>b[1]-a[1]).slice(0,3):[[sample.label,0]];
 const score=top[0][1], correct=top[0][0]===+$("activity").value-1;
 $("metrics").innerHTML=[
   metric("Valeur efficace",decimal(Math.sqrt(mean(norm.map(v=>v*v)))),unit,"wave",colors[0],spark(norm)),
   metric("Amplitude maximale",decimal(Math.max(...norm)),unit,"peak",colors[1],spark(norm.filter((_,i)=>i%3===0))),
   metric("Fréquence dominante",decimal(freq,1),"Hz","bars",colors[3],spark(power,true)),
   metric("Score du modèle",decimal(score*100,1),"%","target",colors[2],`<svg class="mini" viewBox="0 0 80 36"><path d="M18 31a22 22 0 1 1 44 0" fill="none" stroke="var(--line)" stroke-width="6" stroke-linecap="round"/><path d="M18 31a22 22 0 1 1 44 0" fill="none" stroke="var(--tone)" stroke-width="6" stroke-linecap="round" pathLength="100" stroke-dasharray="${score*100} 100"/></svg>`)
 ].join("");
 const unseen=+$("subject").value===DATA.held;
 if(!sample.scores){
   $("metrics").lastElementChild.outerHTML=metric("Classe prédite","a"+pad(sample.label+1),"","target",colors[2]);
   $("prediction").innerHTML=`<h2>Prédiction · ${DATA.labels[sample.label]}</h2><p>${unseen?"Sujet exclu de l’apprentissage.":"Sujet utilisé pour l’apprentissage."} Ce modèle ne fournit pas de probabilités.</p>`;
   return;
 }
 $("prediction").innerHTML=`<h2>${icon("target")} Prédiction · ${models[DATA.model]||DATA.model} <span>${correct?"Activité reconnue":"Prédiction incorrecte"}</span></h2>
 <p>${unseen?"Sujet exclu de l’apprentissage.":"Sujet utilisé pour l’apprentissage. Les scores sont indicatifs."} La prédiction utilise les 45 canaux du segment. Le score de la première classe est une estimation non calibrée.</p>
 <div class="probabilities">${top.map(([i,v])=>`<div><div class="row">${DATA.labels[i]}<b>${percent(v,1)}</b></div><div class="track"><div style="width:${100*v}%"></div></div></div>`).join("")}</div>`;
}

// Le graphique statique et le curseur sont séparés pour ne redessiner que le curseur.
function draw(){
 if(!series||currentPage!=="observation")return;
 const {width:w,height:h}=$("plot").getBoundingClientRect();
 if(!w||!h)return;
 const freq=state.spectrum;
 const rows=freq?spectra:series;
 const visible=rows.filter((_,i)=>state.visible[i]).flat();
 const min=freq?0:Math.min(...visible), max=Math.max(...visible);
 const target=(max-min||1)/5, power=10**Math.floor(Math.log10(target));
 const step=power*[1,1.5,2,2.5,3,4,5,7.5,10].find(x=>x*power>=target);
 const low=Math.floor(min/step)*step, high=Math.max(low+step,Math.ceil(max/step)*step);
 const left=w<440?39:48, right=w-14, top=36, bottom=h-35;
 const xmax=freq?DATA.fs/2:duration;
 const x=v=>left+v/xmax*(right-left);
 const y=v=>bottom-(v-low)/(high-low)*(bottom-top);
 const coord=i=>x(freq?(i+1)/duration:i/DATA.fs);
 plot={left,right,top,bottom,xmax,x,y,coord,rows};
 $("unit").textContent=freq?"Puissance · Hz":sensors[$("sensor").selectedIndex];
 const grid=[];
 const label=(u,v,text,anchor)=>`<text x="${u}" y="${v}" text-anchor="${anchor}" fill="var(--muted)">${text}</text>`;
 for(let i=0;i<=Math.round((high-low)/step);i++){
   const val=low+i*step;
   const tick=+val.toPrecision(8);
   const text=Math.abs(tick)<1e-10?"0":Math.abs(tick)<.001?tick.toExponential(0):decimal(tick,Math.min(5,String(tick).split(".")[1]?.length||0));
   grid.push(`<path d="M${left} ${y(val)}H${right}" stroke="var(--line)" stroke-dasharray="${Math.abs(val)<1e-10?'0':'4 4'}"/>`,label(left-12,y(val)+4,text,"end"));
 }
 const steps=w>670?10:5;
 for(let i=0;i<=steps;i++){
   const val=i*xmax/steps;
   grid.push(`<path d="M${x(val)} ${top}V${bottom}" stroke="var(--line)" opacity=".7" stroke-dasharray="4 4"/>`,
     label(x(val),bottom+22,decimal(val,Number.isInteger(val)?0:val*2%1===0?1:2)+(freq?"":" s"),"middle"));
 }
 rows.forEach((values,k)=>{
   if(!state.visible[k])return;
   const path=values.map((v,i)=>`${i?"L":"M"}${coord(i).toFixed(2)} ${y(v).toFixed(2)}`).join("");
   grid.push(`<path d="${path}" fill="none" stroke="${colors[k]}" stroke-width="${w<440?1.6:2.15}" stroke-linejoin="round" stroke-linecap="round"/>`);
 });
 $("graph").innerHTML=grid.join("");
 moveCursor();
}
let frequencyBin=0;
function moveCursor(){
 if(!plot)return;
 const {left,right,top,bottom,coord,rows,y}=plot;
 const freq=state.spectrum;
 const j=freq?frequencyBin:Math.min(n-1,Math.round(state.t*DATA.fs));
 const x=coord(j), tag=Math.min(right-26,Math.max(left+26,x));
 const text=freq?decimal((j+1)/duration,1)+" Hz":decimal(j/DATA.fs)+" s";
 const dots=rows.map((values,i)=>{
   $("axes").children[i].querySelector("b").textContent=state.visible[i]?decimal(values[j],freq?3:2):"";
   return state.visible[i]?`<circle cx="${x}" cy="${y(values[j])}" r="4.7" fill="${colors[i]}" stroke="var(--paper)" stroke-width="2"/>`:"";
 });
 $("cursor").innerHTML=`<line x1="${x}" x2="${x}" y1="${top-5}" y2="${bottom}" stroke="var(--ink)" stroke-opacity=".62" stroke-dasharray="4 3"/>
 <rect x="${tag-30}" y="6" width="60" height="22" rx="6" fill="var(--ink)"/>
 <text x="${tag}" y="21" fill="var(--paper)" text-anchor="middle" font-weight="600">${text}</text>${dots.join("")}`;
 $("time").textContent=decimal(state.t);
 $("seek").value=state.t;
 $("seek").style.setProperty("--pos",state.t/duration*100+"%");
}
function point(e){
 if(!plot||state.playing)return;
 const fraction=Math.max(0,Math.min(1,(e.clientX-$("plot").getBoundingClientRect().left-plot.left)/(plot.right-plot.left)));
 if(state.spectrum)frequencyBin=Math.max(0,Math.min(spectra[0].length-1,Math.round(fraction*n/2)-1));
 else state.t=Math.min(n-1,Math.round(fraction*n))/DATA.fs;
 moveCursor();
}
$("plot").onpointermove=point;
$("plot").onpointerdown=e=>{pause();point(e)};
function pause(){
 state.playing=false;
 cancelAnimationFrame(frame);
 $("play").innerHTML=icon("play");
 $("play").setAttribute("aria-label","Lecture");
}
function tick(now){
 state.t=Math.min(duration,state.t+(now-last)*Number($("speed").value)/1000);
 last=now;
 moveCursor();
 if(state.t>=duration)pause();
 else frame=requestAnimationFrame(tick);
}
$("play").onclick=()=>{
 if(state.playing)return pause();
 if(state.t>=duration)state.t=0;
 state.playing=true;
 $("play").innerHTML=icon("pause");
 $("play").setAttribute("aria-label","Pause");
 last=performance.now();
 frame=requestAnimationFrame(tick);
};
$("reset").onclick=()=>{pause();state.t=0;moveCursor()};
$("seek").oninput=()=>{pause();state.t=+$("seek").value;moveCursor()};
function switchMode(freq){
 pause();
 state.spectrum=freq;
 $("timeMode").setAttribute("aria-pressed",!freq);
 $("freqMode").setAttribute("aria-pressed",freq);
 document.querySelector(".player").hidden=freq;
 if(freq)frequencyBin=spectra[0].indexOf(Math.max(...spectra[0]));
 draw();
}
$("timeMode").onclick=()=>switchMode(false);
$("freqMode").onclick=()=>switchMode(true);
$("expand").onclick=()=>{
 const wide=$("scope").classList.toggle("wide");
 $("expand").innerHTML=icon(wide?"x":"expand");
 $("expand").title=wide?"Réduire":"Agrandir";
 $("expand").setAttribute("aria-label",$("expand").title);
 draw();
};
document.onkeydown=e=>{
 if($("modal").open)return;
 if(e.key==="Escape" && $("scope").classList.contains("wide"))$("expand").click();
 if(e.code==="Space" && e.target===document.body && currentPage==="observation" && !state.spectrum){
   e.preventDefault();$("play").click();
 }
};
new ResizeObserver(draw).observe($("plot"));

function currentFolds(){
 return DATA.folds[$("scenario").value].filter(f=>!+$("fold").value||f.subject===+$("fold").value);
}
function confusion(folds){
 return DATA.labels.map((_,i)=>DATA.labels.map((_,j)=>folds.reduce((s,f)=>s+f.confusion[i][j],0)));
}
function performanceView(){
 const folds=currentFolds(), cm=confusion(folds);
 const count=cm.flat().reduce((a,b)=>a+b);
 const f1=mean(folds.map(f=>f.f1));
 const sd=folds.length>1?Math.sqrt(folds.reduce((sum,f)=>sum+(f.f1-f1)**2,0)/(folds.length-1)):0;
 $("scores").innerHTML=[
   metric("F1 macro",decimal(f1*100),"%","target",colors[0]),
   metric("Exactitude",decimal(100*mean(folds.map(f=>f.accuracy))),"%","chart",colors[1]),
   metric("Écart-type du F1",folds.length>1?decimal(sd*100):"—",folds.length>1?"points":"","wave",colors[3]),
   metric("Segments évalués",decimal(count,0),"","layers",colors[2])
 ].join("");
 const ids=DATA.labels.map((_,i)=>pad(i+1));
 const matrix=$("matrix");
 matrix.innerHTML="<i></i>"+ids.map(id=>`<small>${id}</small>`).join("");
 let biggest=-1,selected;
 cm.forEach((row,i)=>{
   const total=row.reduce((a,b)=>a+b);
   matrix.insertAdjacentHTML("beforeend",`<small>${ids[i]}</small>`);
   row.forEach((v,j)=>{
     const cell=document.createElement("button");
     cell.style.background=`rgba(0,170,147,${v ? .16+.84*Math.sqrt(v/total) : .045})`;
     const text=`${DATA.labels[i]} → ${DATA.labels[j]} · ${v} / ${total} (${percent(v/total,1)})`;
     cell.title=text;
     cell.setAttribute("aria-label",text);
     cell.onmouseenter=cell.onclick=cell.onfocus=()=>{
       matrix.querySelector(".chosen")?.classList.remove("chosen");
       cell.classList.add("chosen");
       $("cellInfo").textContent=text;
     };
     matrix.append(cell);
     if(i!==j&&v>biggest){biggest=v;selected=cell}
   });
 });
 selected.click();
 const classes=DATA.labels.map((label,i)=>{
   const score=mean(folds.map(f=>{
     const row=f.confusion[i].reduce((a,b)=>a+b),col=f.confusion.reduce((a,r)=>a+r[i],0);
     return 2*f.confusion[i][i]/(row+col);
   }));
   return {score,label,i};
 });
 $("classes").innerHTML=classes.sort((a,b)=>a.score-b.score).map(({score,label,i})=>
   `<div class="row"><span>${ids[i]} · ${label}</span><div class="track"><div style="width:${score*100}%"></div></div><b>${percent(score,1)}</b></div>`).join("");
}
$("scenario").onchange=$("fold").onchange=performanceView;
function sortedResults(){
 const key=$("sort").value;
 const dir=["dimension","predict_s"].includes(key)?1:-1;
 return DATA.summary.filter(s=>$("family").value==="all"||s.category===$("family").value)
   .sort((a,b)=>dir*(a[key]-b[key]));
}
function experimentView(){
 const rows=sortedResults();
 $("count").textContent=rows.length+" scénario"+(rows.length>1?"s":"");
 $("ranking").innerHTML=rows.map(r=>`<tr>
   <td><button>${scenarioName(r)}</button></td><td>${decimal(+r.dimension,Number.isInteger(+r.dimension)?0:2)}</td>
   <td>${r.imus}</td><td>${decimal(100*r.f1)} ± ${percent(+r.f1_sd)}</td><td>${percent(+r.accuracy)}</td><td>${decimal(+r.predict_s,3)} s</td>
   </tr>`).join("");
 [...$("ranking").children].forEach((tr,i)=>tr.onclick=()=>{
   $("scenario").value=rows[i].name;
   $("fold").value=0;
   history.replaceState(null,"","#performances");
   choosePage();
 });
}
$("sort").onchange=$("family").onchange=experimentView;
$("export").onclick=()=>{
 let rows,suffix;
 if(currentPage==="observation"){
   const start=9*state.imu+3*$("sensor").selectedIndex;
   rows=[["temps_s",...DATA.channels.slice(start,start+3)],...series[0].map((_,i)=>[i/DATA.fs,...series.map(values=>values[i])])];
   suffix=`a${pad($("activity").value)}_p${$("subject").value}_s${pad($("segment").value)}_${DATA.channels[start].slice(0,-2)}`;
 }else if(currentPage==="performances"){
   rows=[["réel / prédit",...DATA.labels],...confusion(currentFolds()).map((row,i)=>[DATA.labels[i],...row])];
   suffix="confusion_"+$("scenario").value+"_"+($("fold").value==="0"?"tous":"p"+$("fold").value);
 }else{
   const subset=sortedResults();
   rows=[Object.keys(subset[0]),...subset.map(Object.values)];
   suffix="experiences_"+$("family").value;
 }
 const csv=rows.map(row=>row.map(v=>'"'+String(v).replaceAll('"','""')+'"').join(";")).join("\r\n");
 const link=document.createElement("a");
 link.href=URL.createObjectURL(new Blob(["\uFEFF"+csv],{type:"text/csv;charset=utf-8"}));
 link.download="DSADS_"+suffix+".csv";
 link.click();
 setTimeout(()=>URL.revokeObjectURL(link.href),2000);
};
choosePage();
loadSample();
