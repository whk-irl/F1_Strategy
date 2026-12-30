"use strict";
// The only browser/server exchange is Streamlit's component protocol. No API keys
// or provider requests cross this boundary; animation stays in this iframe.
const $ = id => document.getElementById(id);
const state = {payload:null, race:null, t:0, playing:!matchMedia('(prefers-reduced-motion: reduce)').matches,
  speed:1, driver:1, labels:true, follow:false, lastFrame:0, lastPanel:0, lastSave:0, rows:new Map(), planKey:null};
const tyreColors = {SOFT:'#f55d62',MEDIUM:'#f0d35a',HARD:'#e4e5e9',INTERMEDIATE:'#63d28d',WET:'#65a3eb',UNKNOWN:'#737d8c'};
const post = (type, body={}) => parent.postMessage({isStreamlitMessage:true,type,...body}, '*');
function height(){post('streamlit:setFrameHeight',{height:Math.ceil(document.documentElement.getBoundingClientRect().height)});}
function send(action,value){save();post('streamlit:setComponentValue',{value:{action,value,nonce:Date.now()+Math.random()},dataType:'json'});}
function txt(id,value){const el=$(id); const next=String(value); if(el.textContent!==next)el.textContent=next;}
function fixed(n,d=1){return n==null||!Number.isFinite(Number(n))?'—':Number(n).toFixed(d);}
function clock(t,full=false){t=Math.max(0,Math.floor(t));let s=String(t%60).padStart(2,'0'),m=String(Math.floor(t/60)%60).padStart(2,'0');return full?`${String(Math.floor(t/3600)).padStart(2,'0')}:${m}:${s}`:`${Math.floor(t/60)}:${s}`;}
function lapTime(t){return t==null?'—':`${Math.floor(t/60)}:${(t%60).toFixed(3).padStart(6,'0')}`;}
function gap(v,leader=false){return leader?'LEADER':v==null?'—':typeof v==='number'?`+${v.toFixed(3)}`:String(v);}
function latest(rows,t,column=0){let lo=0,hi=(rows||[]).length;while(lo<hi){const mid=(lo+hi)>>>1;if(rows[mid][column]<=t)lo=mid+1;else hi=mid;}return lo?rows[lo-1]:null;}
function latestEvent(rows,t){let lo=0,hi=(rows||[]).length;while(lo<hi){const mid=(lo+hi)>>>1;if(rows[mid].t<=t)lo=mid+1;else hi=mid;}return lo?rows[lo-1]:null;}
function save(){if(!state.race)return;try{sessionStorage.setItem('pitwall-playback',JSON.stringify({id:state.race.id,t:state.t,playing:state.playing,speed:state.speed,labels:state.labels,follow:state.follow}));}catch(_){}}
function setOptions(id,values,selected){const el=$(id);el.replaceChildren(...values.map(([v,label])=>{const op=document.createElement('option');op.value=v;op.textContent=label;return op;}));el.value=selected;}
const batteryKeys=['recovery','pace','tyre','charge'];
let batteryInitialized=false;
function batteryContext(){
  const target=$('battery-target').value,base=state.payload?.battery_contexts?.[target];
  if(!base)return null;
  if(target==='current'&&(!state.race||base.session_key!==state.race.id||base.driver_number!==state.driver))return null;
  const completed=target==='current'?(completedLap(state.driver)?.[2]||0):0;
  const flag=target==='current'?flagState().flag:'';
  const status=flag==='RED FLAG'?4:flag.includes('VIRTUAL')?3:flag.includes('SAFETY CAR')||flag==='SC IN THIS LAP'?2:flag==='YELLOW FLAG'?1:0;
  return {...base,target,completed_laps:completed,last_status:status,pit_lap:Number($('battery-pit').value)};
}
function renderBattery(result){
  if(!batteryInitialized){if(result?.settings)for(const key of batteryKeys)$(`battery-${key}`).value=result.settings[key];batteryInitialized=true;}
  const context=batteryContext(),remaining=context?context.total_laps-context.completed_laps:0;
  $('battery-run').disabled=!context||remaining<=0;
  txt('battery-context',context?`${context.label} · ${Math.max(0,remaining)} laps remaining · assumed battery inputs`:'Race distance unavailable; select a prepared race.');
  if(!result){txt('battery-result','');return;}
  if(result.error){txt('battery-result',result.error);return;}
  if(!context||['target','session_key','driver_number','total_laps','completed_laps','last_status','pit_lap'].some(key=>context[key]!==result.context[key])||batteryKeys.some(key=>Number($(`battery-${key}`).value)!==result.settings[key])){txt('battery-result','Race context or assumptions changed. Preview again.');return;}
  const delta=Number(result.delta_s),sign=delta>0?'+':'';
  txt('battery-result',`Start: ${result.start_mode} · final charge: ${fixed(result.final_charge_mj,2)} MJ\nConserve: ${result.conserve_laps} laps · push: ${result.push_laps} laps\nTime vs balanced: ${sign}${fixed(delta,2)} s (negative is faster)${result.outside_recovery_training_range?'\nRecovery assumption is outside the training range.':''}`);
}
function render(payload){
  state.payload=payload;
  const preparation=payload.next_race;$('next-race').hidden=!preparation;
  if(preparation){txt('next-race-title',`${preparation.is_upcoming?'NEXT RACE':'PREPARED RACE'} · ${preparation.label}`);txt('next-race-detail',`${new Date(preparation.date_start).toLocaleString()} · ${preparation.race_laps} laps · ${preparation.sessions} completed pre-race sessions · snapshot ${new Date(preparation.as_of).toLocaleString()} · experimental battery policy`);}
  const target=$('battery-target').value,contexts=payload.battery_contexts||{},keys=Object.keys(contexts);
  setOptions('battery-target',keys.map(key=>[key,key==='next'?`Pre-race snapshot · ${contexts[key].label}`:'Selected race / driver']),keys.includes(target)?target:keys.includes('next')?'next':keys[0]);
  const standby=(!!payload.notice||!payload.race)&&!!contexts.next;
  $('battery-standby').hidden=!standby;(standby?$('battery-standby'):$('battery-home')).append($('battery-panel'));
  renderBattery(payload.battery_result);
  setOptions('season',payload.years.map(y=>[y,y]),payload.year);
  setOptions('session',payload.catalog.map(s=>[s.session_key,`${s.circuit_short_name} · ${s.country_name}`]),payload.race?.id||payload.catalog.at(-1)?.session_key);
  $('replay-mode').classList.toggle('active',payload.mode==='replay');$('live-mode').classList.toggle('active',payload.mode==='live');
  $('season').disabled=payload.mode==='live';$('session').disabled=payload.mode==='live';
  $('notice').hidden=!payload.notice;$('race-content').hidden=!!payload.notice||!payload.race;
  txt('feed-label',payload.mode==='live'?'LIVE CONNECTION':'RECORDED TELEMETRY');
  if(payload.notice){state.race=null;txt('notice-title',payload.notice.title);txt('notice-detail',payload.notice.detail);txt('event-title','Live race center');txt('event-subtitle','Connected to the paddock. Ready when the lights go out.');txt('round-title',`OPENF1 / ${payload.year}`);height();return;}
  const race=payload.race;if(!race)return;
  if(state.race?.id!==race.id){
    state.t=Math.min(race.duration*.53,3600);state.planKey=null;
    try{const saved=JSON.parse(sessionStorage.getItem('pitwall-playback'));if(saved?.id===race.id){state.t=saved.t;state.playing=saved.playing;state.speed=saved.speed;state.labels=saved.labels;state.follow=saved.follow;}}catch(_){}
  }
  state.race=race;state.driver=payload.driver;
  if(!race.drivers.some(d=>d.driver_number===state.driver))state.driver=race.drivers[0]?.driver_number;
  if(payload.mode==='live'){state.t=Math.max(0,race.duration-20);state.playing=false;state.snapshotAt=performance.now();}
  state.t=Math.max(0,Math.min(state.t,race.duration));
  const m=race.meta;
  const eventNames={Monza:'Italian',Melbourne:'Australian',Shanghai:'Chinese',Suzuka:'Japanese',Montreal:'Canadian','Monte Carlo':'Monaco',Catalunya:'Spanish',Spielberg:'Austrian',Silverstone:'British','Spa-Francorchamps':'Belgian',Hungaroring:'Hungarian',Zandvoort:'Dutch',Baku:'Azerbaijan',Singapore:'Singapore'};
  txt('event-title',`${eventNames[m.circuit_short_name]||m.location} Grand Prix`);txt('event-subtitle',`${m.location}  /  ${new Date(m.date_start).toLocaleDateString('en-GB',{day:'2-digit',month:'long',year:'numeric',timeZone:'UTC'})}  /  ${m.session_name}`);
  txt('round-title',`FORMULA 1 / ${m.year} SEASON`);txt('total-laps',payload.mode==='live'?'/ —':`/ ${race.total_laps}`);txt('map-name',m.circuit_short_name.toUpperCase());txt('map-location',m.circuit_short_name.toUpperCase());
  txt('map-source',payload.mode==='live'?'DELAYED GPS · 15s REFRESH':'RECORDED GPS · INTERPOLATED');
  txt('playback-label',payload.mode==='live'?'LIVE TIMING · DELAYED':'RACE REPLAY');
  for(const id of ['play','restart','seek','playback-speed'])$(id).disabled=payload.mode==='live';
  $('playback-speed').value=state.speed;$('labels').classList.toggle('active',state.labels);$('labels').setAttribute('aria-pressed',String(state.labels));$('focus').classList.toggle('active',state.follow);$('focus').setAttribute('aria-pressed',String(state.follow));
  buildTower();fitTrack();updatePanels();height();
}
function driverInfo(number){return state.race.drivers.find(d=>d.driver_number===number)||{driver_number:number,name_acronym:String(number),full_name:'Unknown driver',team_colour:'73839b',team_name:'—'};}
function currentLap(number){return latest(state.race.laps[number],state.t);}
function completedLap(number){const rows=state.race.laps[number]||[];for(let i=rows.length-1;i>=0;i--)if(rows[i][1]!=null&&rows[i][1]<=state.t)return rows[i];return null;}
function currentStint(number,lap){return state.race.stints.filter(s=>s.driver_number===number&&s.lap_start<=lap).sort((a,b)=>a.stint_number-b.stint_number).at(-1);}
function isOut(number){const laps=state.race.laps[number]||[];const last=laps.at(-1);return last&&last[2]<state.race.total_laps-2&&state.t>(last[1]??last[0]+120)+180&&state.trackFlag!=='RED FLAG';}
function buildTower(){
  const tower=$('timing-tower');tower.replaceChildren();state.rows.clear();
  for(const d of state.race.drivers){
    const row=document.createElement('button');row.className='timing-row';row.dataset.driver=d.driver_number;row.style.setProperty('--team',`#${d.team_colour||'73839b'}`);row.setAttribute('aria-label',`Follow ${d.full_name}`);
    row.innerHTML='<span class="position"></span><span class="timing-name"><i class="team-line"></i><span></span></span><span class="tyre unknown">?</span><span class="timing-gap"></span>';
    row.querySelector('.timing-name span').textContent=d.name_acronym||d.driver_number;
    row.onclick=()=>{if(state.driver===d.driver_number)return;state.driver=d.driver_number;state.planKey=null;updatePanels();drawTrack();send('driver',d.driver_number);};
    state.rows.set(d.driver_number,row);tower.append(row);
  }
}
function flagState(){
  const messages=state.race.messages.filter(m=>m.t<=state.t);
  let flag='TRACK CLEAR',style='',neutral=false;const yellow=new Set();
  for(const m of messages){const s=(m.message||'').toUpperCase();
    const sector=s.match(/TRACK SECTOR (\d+)/)?.[1]||'TRACK';
    if(['YELLOW','DOUBLE YELLOW'].includes(m.flag))yellow.add(sector);
    if(m.flag==='CLEAR')yellow.delete(sector);
    if(s.includes('RED FLAG')||m.flag==='RED'){flag='RED FLAG';style='red';neutral=true;}
    if(s.includes('SAFETY CAR DEPLOYED')&&!s.includes('VIRTUAL')){flag='SAFETY CAR';style='yellow';neutral=true;}
    if(s.includes('VIRTUAL SAFETY CAR DEPLOYED')){flag='VIRTUAL SAFETY CAR';style='yellow';neutral=true;}
    if(s.includes('SAFETY CAR IN THIS LAP')){flag='SC IN THIS LAP';style='yellow';neutral=true;}
    if(s.includes('VIRTUAL SAFETY CAR ENDING')||s.includes('SAFETY CAR IN THE PIT LANE')||m.flag==='GREEN'||s.includes('GREEN LIGHT')){flag='TRACK CLEAR';style='';neutral=false;}
    if(s==='SESSION STARTED'||s==='RACE START'||s==='STANDING START'){flag='TRACK CLEAR';style='';neutral=false;yellow.clear();}
    if(m.flag==='CHEQUERED'){flag='CHEQUERED FLAG';style='';}
  }
  if(flag==='TRACK CLEAR'&&yellow.size){flag='YELLOW FLAG';style='yellow';}
  return {flag,style,neutral};
}
function updatePanels(){
  const r=state.race;if(!r)return;
  const flag=flagState();state.trackFlag=flag.flag;
  const order=r.drivers.map(d=>({d,p:latest(r.positions[d.driver_number],state.t)?.[1]??99})).sort((a,b)=>a.p-b.p||a.d.driver_number-b.d.driver_number);
  let leaderLap=1;
  for(const {d,p} of order){
    const n=d.driver_number,row=state.rows.get(n),lap=currentLap(n),stint=currentStint(n,lap?.[2]||1),int=latest(r.intervals[n],state.t);
    row.style.order=p;row.classList.toggle('selected',n===state.driver);row.setAttribute('aria-pressed',String(n===state.driver));
    row.querySelector('.position').textContent=p<99?p:'—';row.querySelector('.position').classList.toggle('top',p<=3);
    const compound=stint?.compound||'UNKNOWN',tyre=row.querySelector('.tyre');tyre.className=`tyre ${compound.toLowerCase()}`;tyre.textContent=compound==='UNKNOWN'?'?':compound[0];
    const g=row.querySelector('.timing-gap'),v=int&&state.t-int[0]<45?int[1]:null;g.textContent=isOut(n)?'NO DATA':gap(v,p===1);g.classList.toggle('leader',p===1||isOut(n));
    $('timing-tower').append(row);if(p===1)leaderLap=lap?.[2]||1;
  }
  txt('leader-lap',leaderLap);$('lap-progress').style.width=state.payload.mode==='live'?'0%':`${leaderLap/r.total_laps*100}%`;txt('race-clock',clock(state.t,true));
  txt('track-status',flag.flag);$('track-status').className=`status-chip ${flag.style}`;
  const weather=latestEvent(r.weather,state.t);txt('air-temp',weather?`${fixed(weather.air_temperature)}°`:'—');txt('track-temp',weather?`${fixed(weather.track_temperature)}°`:'—');txt('wind',weather?`${fixed(weather.wind_speed)} m/s`:'—');
  const n=state.driver,d=driverInfo(n),lap=currentLap(n),done=completedLap(n),stint=currentStint(n,lap?.[2]||1),compound=stint?.compound||'UNKNOWN';
  const age=stint?Math.max(0,(lap?.[2]||1)-stint.lap_start+(stint.tyre_age_at_start||0)):null;
  const p=latest(r.positions[n],state.t)?.[1];const interval=latest(r.intervals[n],state.t);
  txt('telemetry-driver',`${d.name_acronym} / ${n}`);$('telemetry-driver').style.setProperty('--team',`#${d.team_colour||'73839b'}`);
  txt('driver-number',n);txt('driver-name',d.full_name);txt('driver-team',d.team_name);txt('driver-position',p?`P${p}`:'P—');document.querySelector('.driver-panel').style.setProperty('--team',`#${d.team_colour||'73839b'}`);
  const ownPits=r.pits.filter(s=>s.driver_number===n&&s.t<=state.t),lastPit=ownPits.at(-1);
  const lane=lastPit?.lane_duration,pitDisplay=lane==null?'—':lane>=60?`${Math.floor(lane/60)}m${fixed(lane%60)}s`:`${fixed(lane)}s`;
  txt('driver-interval',interval&&state.t-interval[0]<45?gap(interval[2],p===1):'—');txt('driver-stops',ownPits.length);txt('driver-last-pit',pitDisplay);txt('driver-lap',lap?.[2]||'—');
  $('driver-last-pit').title=lane==null?'No completed stop recorded':`Recorded lane time ${fixed(lane,3)} s${lastPit.stop_duration==null?'':` · stationary service ${fixed(lastPit.stop_duration,3)} s`}${lane>45?' · extended stop, excluded from routine forecast':''}`;
  $('tyre-badge').className=`tyre ${compound.toLowerCase()}`;txt('tyre-badge',compound==='UNKNOWN'?'?':compound[0]);txt('tyre-name',compound);txt('tyre-age',age==null?'AGE UNAVAILABLE':`${age} LAPS ON TYRE`);txt('stint-label',`STINT ${stint?.stint_number||'—'}`);
  const history=r.stints.filter(s=>s.driver_number===n&&s.lap_start<=(lap?.[2]||1));
  $('stint-history').replaceChildren(...history.map(s=>{const el=document.createElement('span');el.style.setProperty('--tyre',tyreColors[s.compound]||tyreColors.UNKNOWN);el.style.width=`${(Math.min(s.lap_end||lap?.[2]||1,lap?.[2]||1)-s.lap_start+1)/r.total_laps*100}%`;el.title=`${s.compound} · lap ${s.lap_start} onwards`;return el;}));
  txt('last-lap',lapTime(done?.[3]));for(let i=1;i<=3;i++)txt(`sector-${i}`,done?.[3+i]==null?'—':fixed(done[3+i],3));
  const msgs=r.messages.filter(m=>m.t<=state.t).slice(-3).reverse();
  const messageKey=msgs.map(m=>m.t+m.message).join('|');
  if($('race-messages').dataset.key!==messageKey){$('race-messages').dataset.key=messageKey;$('race-messages').replaceChildren(...msgs.map(m=>{const el=document.createElement('div');el.className=`race-message ${m.flag==='RED'?'red':m.flag==='YELLOW'||(m.message||'').includes('SAFETY CAR')?'yellow':''}`;const time=document.createElement('time');time.textContent=clock(m.t,true)+' / '+(m.category||'RACE CONTROL').toUpperCase();const text=document.createElement('span');text.textContent=m.message;el.append(time,text);return el;}));if(!msgs.length){const p=document.createElement('p');p.className='empty-message';p.textContent='No race-control messages at this point in the race.';$('race-messages').append(p);}height();}
  txt('follow-caption',`FOLLOWING ${d.name_acronym} · #${n}${isOut(n)?' · NO LAP DATA':''}`);
  const gps=latest(r.locations[n],state.t);txt('gps-health',gps&&state.t-gps[0]<10?'GPS POSITION FEED':'POSITION UNAVAILABLE');
  updateTelemetry();updateStrategy(compound,age,lap?.[2]||1,history,flag,weather);renderBattery(state.payload.battery_result);
  txt('playback-time',`${clock(state.t)} / ${clock(r.duration)}`);$('seek').value=state.t/r.duration*1000;$('seek').style.setProperty('--progress',`${state.t/r.duration*100}%`);
  txt('play',state.playing?'Ⅱ':'▶');$('play').setAttribute('aria-label',state.playing?'Pause replay':'Play replay');
  const liveAge=state.payload.freshness==null?null:state.payload.freshness+(performance.now()-state.snapshotAt)/1000;
  const liveDelay=liveAge==null?null:Math.max(liveAge,r.duration-state.t+(performance.now()-state.snapshotAt)/1000);
  txt('playback-status',state.payload.mode==='live'?(liveAge==null?'NO SIGNAL':liveAge<35?'BUFFERED':'STALE'):state.playing?'PLAYING':'PAUSED');
  txt('feed-label',state.payload.mode==='live'?(liveDelay==null?'LIVE · NO SIGNAL':`LIVE · ${fixed(liveDelay,0)}s DELAY`):'RECORDED TELEMETRY');
}
function updateTelemetry(){
  const rows=state.payload.driver===state.driver?state.payload.telemetry:[],sample=latest(rows,state.t);
  const valid=sample&&state.t-sample[0]<3&&!isOut(state.driver);const v=valid?sample:null;
  txt('speed',v?.[1]??'—');txt('gear',v?(v[4]===0?'N':v[4]??'—'):'—');txt('rpm',v?.[6]==null?'— RPM':`${Number(v[6]).toLocaleString('en-US')} RPM`);
  txt('throttle-value',v?.[2]==null?'—':`${v[2]}%`);txt('brake-value',v?.[3]==null?'—':`${v[3]}%`);
  $('throttle-bar').style.width=`${v?.[2]||0}%`;$('brake-bar').style.width=`${v?.[3]||0}%`;
  const drs=v?.[5],open=[10,12,14].includes(drs);txt('drs',drs==null?'DRS —':open?'DRS OPEN':drs===8?'DRS AVAILABLE':[0,1].includes(drs)?'DRS CLOSED':'DRS UNKNOWN');$('drs').classList.toggle('open',open);
  const trace=valid?rows.filter(p=>p[0]>=state.t-16&&p[0]<=state.t&&p[1]!=null):[];
  $('speed-trace').setAttribute('d',trace.map((p,i)=>`${i?'L':'M'}${((p[0]-state.t+16)/16*230).toFixed(1)},${(25-p[1]/380*24).toFixed(1)}`).join(' '));
}
function nominalPlan(remaining,compound,age,mask,pitLoss){
  // Finite-horizon lap-cost DP. A stop serves the current tyres this lap and
  // starts the chosen compound next lap. Two dry compounds are required.
  const rates=[.08,.05,.03],cliffs=[22,32,42],offset=[0,.25,.55],memo=new Map();
  function solve(left,c,a,used){
    if(left===0)return {cost:(used&(used-1))===0?1e5:0,actions:[]};
    const key=`${left},${c},${a},${used}`;if(memo.has(key))return memo.get(key);
    const lapCost=offset[c]+rates[c]*a+Math.max(0,a-cliffs[c])*rates[c]*3;
    let tail=solve(left-1,c,a+1,used),best={cost:lapCost+tail.cost,actions:[-1,...tail.actions]};
    if(left>1)for(let next=0;next<3;next++){tail=solve(left-1,next,0,used|(1<<next));const cost=lapCost+pitLoss+tail.cost;if(cost<best.cost)best={cost,actions:[next,...tail.actions]};}
    memo.set(key,best);return best;
  }
  return solve(remaining,compound,age,mask).actions;
}
function pitForecast(flag){
  const base=state.payload.pit_time;if(!base)return null;
  const measured=state.race.pits.filter(p=>p.t<=state.t&&p.lane_duration>=12&&p.lane_duration<=45).map(p=>Number(p.lane_duration)).sort((a,b)=>a-b);
  const median=measured.length?measured[Math.floor(measured.length/2)]:base.lane_s;
  const weight=measured.length/(measured.length+8),shift=weight*(median-base.lane_s);
  const factor=flag.neutral?.6:1;
  return {lane:base.lane_s+shift,low:base.lane_low_s+shift,high:base.lane_high_s+shift,
    net:Math.max(0,base.net_loss_s+shift)*factor,netLow:Math.max(0,base.net_low_s+shift)*factor,
    netHigh:Math.max(0,base.net_high_s+shift)*factor,observed:measured.length};
}
function projectedRejoin(loss){
  const r=state.race,n=state.driver,ownPos=latest(r.positions[n],state.t)?.[1],ownLap=currentLap(n)?.[2];
  const ownGap=latest(r.intervals[n],state.t),ownTime=ownPos===1?0:Number(ownGap?.[1]);
  if(!ownPos||!Number.isFinite(ownTime)||!ownLap||(ownPos!==1&&(!ownGap||state.t-ownGap[0]>45)))return null;
  let comparable=0,passed=0;
  for(const d of r.drivers){const other=d.driver_number;if(other===n||isOut(other)||currentLap(other)?.[2]!==ownLap)continue;
    const position=latest(r.positions[other],state.t)?.[1],interval=latest(r.intervals[other],state.t);
    if(position<=ownPos||!interval||state.t-interval[0]>45)continue;
    const gapBehind=Number(interval[1])-ownTime;if(!Number.isFinite(gapBehind)||gapBehind<=0)continue;
    comparable++;if(gapBehind<loss)passed++;
  }
  return comparable?ownPos+passed:null;
}
function undercutWatch(){
  const r=state.race,n=state.driver,p=latest(r.positions[n],state.t)?.[1],lap=currentLap(n)?.[2];
  if(!p||!lap)return null;
  const own=latest(r.intervals[n],state.t),ownGap=p===1?0:Number(own?.[1]);
  if(!Number.isFinite(ownGap))return null;
  for(const rival of r.drivers){const other=rival.driver_number,otherP=latest(r.positions[other],state.t)?.[1];
    if(otherP<=p||currentLap(other)?.[2]!==lap)continue;
    const recent=r.pits.some(stop=>stop.driver_number===other&&stop.t<=state.t&&state.t-stop.t<180);
    if(!recent)continue;
    const gap=latest(r.intervals[other],state.t),seconds=Number(gap?.[1])-ownGap;
    if(gap&&state.t-gap[0]<45&&seconds>0&&seconds<10)return rival.name_acronym||`#${other}`;
  }
  return null;
}
function updateStrategy(compound,age,lap,history,flag,weather){
  const finished=(completedLap(state.driver)?.[2]||0)>=state.race.total_laps;
  const dry=['SOFT','MEDIUM','HARD'],remaining=finished?0:Math.max(0,state.race.total_laps-lap+1),forecast=pitForecast(flag),pitLoss=forecast?.net;
  txt('pit-lane',forecast?`${fixed(forecast.lane)} s`:'—');txt('pit-loss',forecast?`${fixed(pitLoss)} s`:'—');
  txt('pit-range',forecast?`Historical 10–90% lane range ${fixed(forecast.low)}–${fixed(forecast.high)} s · nominal loss range ${fixed(forecast.netLow)}–${fixed(forecast.netHigh)} s · ${forecast.observed} earlier routine stops in this race`:'No measured pit-time model available.');
  const risk=$('pit-risk'),rejoin=forecast?projectedRejoin(pitLoss):null,low=forecast?projectedRejoin(forecast.netLow):null,high=forecast?projectedRejoin(forecast.netHigh):null,watch=undercutWatch();
  risk.classList.toggle('warning',rejoin!=null&&rejoin>(latest(state.race.positions[state.driver],state.t)?.[1]||99)||!!watch);
  const positionText=rejoin==null?'Rejoin position unavailable · waiting for comparable timing gaps':`Pit now: projected rejoin P${rejoin}${low!=null&&high!=null?` (P${low}–P${high} range)`:''}`;
  txt('pit-risk',`${positionText}${watch?` · UNDERCUT WATCH: ${watch} stopped recently`:''}`);
  const key=[state.race.id,state.driver,lap,compound,age,flag.flag,isOut(state.driver),finished,state.payload.mode,weather?.rainfall,Math.round((pitLoss||0)*2)].join('|');if(state.planKey===key)return;state.planKey=key;
  $('plan-bar').replaceChildren();
  if(pitLoss==null){txt('strategy-action','Plan unavailable');txt('strategy-detail','No measured pit-time forecast is available for this race.');txt('next-compound','—');return;}
  if(state.payload.mode==='live'){txt('strategy-action','Plan unavailable');txt('strategy-detail','The live feed does not confirm total race distance. Use Strategy Lab for a configured simulation.');txt('next-compound','—');return;}
  if(!dry.includes(compound)||weather?.rainfall||isOut(state.driver)||remaining===0||remaining>100||flag.flag==='RED FLAG'){txt('strategy-action',isOut(state.driver)?'No lap data':remaining===0?'Race complete':flag.flag==='RED FLAG'?'Race suspended':'Plan unavailable');txt('strategy-detail','The nominal dry model does not cover this race state.');txt('next-compound','—');return;}
  let mask=0;for(const s of history){const idx=dry.indexOf(s.compound);if(idx>=0)mask|=1<<idx;}
  const actions=nominalPlan(remaining,dry.indexOf(compound),age||0,mask,pitLoss),first=actions.findIndex(a=>a>=0);
  txt('strategy-action',first===0?'Pit this lap':first>0?'Stay out':'Run to the flag');
  txt('strategy-detail',first>=0?`Nominal stop on lap ${lap+first}. ${first===0?'Fit':'Then switch to'} ${dry[actions[first]].toLowerCase()} tyres.${flag.neutral?' Neutralised pit-loss assumption.':''}`:'The current compound can complete the remaining distance in this nominal model.');
  txt('next-compound',first>=0?dry[actions[first]]:'—');
  let c=compound,start=0;for(let i=0;i<=actions.length;i++){if(actions[i]>=0||i===actions.length){const el=document.createElement('span');el.style.width=`${(i-start+1)/Math.max(1,remaining)*100}%`;el.style.setProperty('--tyre',tyreColors[c]);el.title=c;$('plan-bar').append(el);if(i<actions.length)c=dry[actions[i]];start=i+1;}}
}
let bounds=null;
function fitTrack(){const points=state.race.track;bounds={minX:Math.min(...points.map(p=>p[0])),maxX:Math.max(...points.map(p=>p[0])),minY:Math.min(...points.map(p=>p[1])),maxY:Math.max(...points.map(p=>p[1]))};drawTrack();}
function carPoint(number,t){
  const rows=state.race.locations[number]||[];const before=latest(rows,t);if(!before||t-before[0]>10||isOut(number))return null;
  // No interpolation over a missing GPS interval or through a red-flag outage.
  const idx=rows.indexOf(before),after=rows[idx+1];if(!after||after[0]-before[0]>3)return before.slice(1);
  const f=(t-before[0])/(after[0]-before[0]);return [before[1]+(after[1]-before[1])*f,before[2]+(after[2]-before[2])*f];
}
function drawTrack(){
  if(!state.race||!bounds)return;
  const canvas=$('track-canvas'),rect=canvas.getBoundingClientRect();if(!rect.width)return;const dpr=devicePixelRatio||1;
  if(canvas.width!==Math.round(rect.width*dpr)||canvas.height!==Math.round(rect.height*dpr)){canvas.width=Math.round(rect.width*dpr);canvas.height=Math.round(rect.height*dpr);}
  const ctx=canvas.getContext('2d');ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,rect.width,rect.height);
  const w=rect.width,h=rect.height,pad=55;
  const rotate=w>h*1.35&&(bounds.maxY-bounds.minY)>(bounds.maxX-bounds.minX)*1.25;
  const orient=p=>rotate?[p[1],-p[0]]:p;
  const view=rotate?{minX:bounds.minY,maxX:bounds.maxY,minY:-bounds.maxX,maxY:-bounds.minX}:bounds;
  const scale=Math.min((w-pad*2)/(view.maxX-view.minX),(h-pad*1.65)/(view.maxY-view.minY))*(state.follow?1.65:1);
  const followed=state.follow?carPoint(state.driver,state.t):null,center=followed?orient(followed):[(view.minX+view.maxX)/2,(view.minY+view.maxY)/2];
  const xy=p=>{const q=orient(p);return [w/2+(q[0]-center[0])*scale,h/2-(q[1]-center[1])*scale];};
  function path(points){ctx.beginPath();points.forEach((p,i)=>{const v=xy(p);i?ctx.lineTo(...v):ctx.moveTo(...v);});}
  ctx.lineCap='round';ctx.lineJoin='round';path(state.race.track);ctx.closePath();ctx.strokeStyle='#29323e';ctx.lineWidth=14;ctx.stroke();ctx.strokeStyle='#606b7b';ctx.lineWidth=9;ctx.stroke();ctx.strokeStyle='#1e2630';ctx.lineWidth=6;ctx.stroke();
  const track=state.race.track,first=xy(track[0]),second=xy(track[2]||track[1]),angle=Math.atan2(second[1]-first[1],second[0]-first[0]);
  ctx.save();ctx.translate(...first);ctx.rotate(angle);for(let i=0;i<4;i++)for(let j=0;j<2;j++){ctx.fillStyle=(i+j)%2?'#d2d6de':'#111722';ctx.fillRect(j*3-3,i*3-6,3,3);}ctx.restore();
  for(const sector of state.race.sectors||[]){const p=xy(sector.point);ctx.fillStyle='#1a2230';ctx.beginPath();ctx.arc(p[0],p[1],10,0,Math.PI*2);ctx.fill();ctx.strokeStyle='#3b4a60';ctx.lineWidth=1;ctx.stroke();ctx.fillStyle='#93a5bd';ctx.font='8px Segoe UI';ctx.textAlign='center';ctx.fillText(sector.label,p[0],p[1]+3);}
  // Draw selected car last, keeping its halo visible when the field is bunched.
  const drivers=[...state.race.drivers].sort((a,b)=>(a.driver_number===state.driver)-(b.driver_number===state.driver));
  for(const d of drivers){const point=carPoint(d.driver_number,state.t);if(!point)continue;const p=xy(point),selected=d.driver_number===state.driver,color=`#${d.team_colour||'bac8db'}`;
    if(selected){const trace=(state.race.locations[d.driver_number]||[]).filter(v=>v[0]>state.t-5&&v[0]<=state.t).map(v=>v.slice(1));if(trace.length>1){path(trace);ctx.strokeStyle=color+'80';ctx.lineWidth=3;ctx.stroke();}ctx.beginPath();ctx.arc(p[0],p[1],11,0,Math.PI*2);ctx.strokeStyle=color+'90';ctx.lineWidth=1;ctx.stroke();ctx.fillStyle=color+'15';ctx.fill();}
    ctx.beginPath();ctx.arc(p[0],p[1],selected?5:3.8,0,Math.PI*2);ctx.fillStyle=color;ctx.fill();ctx.strokeStyle=selected?'#fff':'#111620';ctx.lineWidth=selected?1.5:1;ctx.stroke();
    if(state.labels||selected){const text=d.name_acronym||String(d.driver_number),lx=p[0]+9,ly=p[1]-10;ctx.font=`${selected?'700':'600'} 8px Segoe UI`;const tw=ctx.measureText(text).width;ctx.fillStyle=selected?'#252f41ee':'#0e141dd9';ctx.fillRect(lx-3,ly-9,tw+7,14);ctx.fillStyle=selected?'#fff':'#c6cfdd';ctx.textAlign='left';ctx.fillText(text,lx,ly+1);}
  }
}
function frame(now){
  const delta=Math.min((now-state.lastFrame)/1000,.1);state.lastFrame=now;
  if(state.race&&(state.playing||state.payload.mode==='live')){if(state.payload.mode==='live'){state.t=Math.max(0,Math.min(state.race.duration-3,state.t+delta));}else if(state.playing){state.t=Math.min(state.race.duration,state.t+delta*state.speed);if(state.t===state.race.duration)state.playing=false;}drawTrack();if(now-state.lastPanel>180){state.lastPanel=now;updatePanels();}if(now-state.lastSave>5000){state.lastSave=now;save();}}
  requestAnimationFrame(frame);
}
$('play').onclick=()=>{if(state.t>=state.race.duration)state.t=0;state.playing=!state.playing;updatePanels();save();};
$('restart').onclick=()=>{state.t=0;state.playing=false;state.planKey=null;updatePanels();save();};
$('seek').oninput=e=>{state.t=e.target.value/1000*state.race.duration;state.planKey=null;updatePanels();drawTrack();save();};
$('playback-speed').onchange=e=>{state.speed=Number(e.target.value);save();};
$('labels').onclick=()=>{state.labels=!state.labels;$('labels').classList.toggle('active',state.labels);$('labels').setAttribute('aria-pressed',String(state.labels));drawTrack();save();};
$('focus').onclick=()=>{state.follow=!state.follow;$('focus').classList.toggle('active',state.follow);$('focus').setAttribute('aria-pressed',String(state.follow));drawTrack();save();};
$('reset-map').onclick=()=>{state.follow=false;$('focus').classList.remove('active');$('focus').setAttribute('aria-pressed','false');drawTrack();save();};
$('session').onchange=e=>send('session',Number(e.target.value));$('season').onchange=e=>send('year',Number(e.target.value));
$('live-mode').onclick=()=>send('mode','live');$('replay-mode').onclick=()=>send('mode','replay');$('return-replay').onclick=()=>send('mode','replay');$('retry').onclick=()=>send('mode',state.payload.mode);$('lab').onclick=()=>send('lab',true);
$('battery-run').onclick=()=>{const context=batteryContext();if(!context||!$('battery-pit').reportValidity())return;const values={target:context.target,completed_laps:context.completed_laps,last_status:context.last_status,pit_lap:context.pit_lap};for(const key of batteryKeys){const input=$(`battery-${key}`);if(!input.reportValidity())return;values[key]=input.valueAsNumber;}state.playing=false;save();txt('battery-result','Previewing remaining race…');send('battery-simulate',values);};
$('battery-target').onchange=()=>renderBattery(state.payload?.battery_result);$('battery-pit').oninput=()=>renderBattery(state.payload?.battery_result);
for(const key of batteryKeys)$(`battery-${key}`).oninput=()=>renderBattery(state.payload?.battery_result);
$('data-note').onclick=()=>$('about-dialog').showModal();$('close-dialog').onclick=()=>$('about-dialog').close();
window.addEventListener('message',e=>{if(e.source===parent&&e.data.type==='streamlit:render')render(e.data.args.payload);});
new ResizeObserver(()=>{height();drawTrack();}).observe(document.body);
post('streamlit:componentReady',{apiVersion:1});height();requestAnimationFrame(frame);
