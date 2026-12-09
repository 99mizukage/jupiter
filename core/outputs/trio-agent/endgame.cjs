'use strict';
const {classifyHand}=require('./combinations.cjs');
const {cover}=require('./quintet.cjs');
const {scoreAction}=require('./strategy.cjs');
const deck=['S','H','D','C'].flatMap(s=>['6','7','8','9','J','Q','K','10','A'].map(r=>r+s));
const points=c=>({A:11,'10':10,K:4,Q:3,J:2}[c.slice(0,-1)]||0);
const sum=cs=>cs.reduce((v,c)=>v+points(c),0);
function subsets(hand,n){const result=[];for(let mask=1;mask<1<<hand.length;mask++){const cards=hand.filter((_,i)=>mask&(1<<i));if(n===undefined||cards.length===n)result.push(cards);}return result;}
function reconstruct(o){
 if(o.stockCount!==0)throw Error('stock-not-empty');
 if(![0,1].includes(o.player)||![0,1].includes(o.leader)||!['lead','response'].includes(o.phase)||!['harbor','arena'].includes(o.site)||!['S','H','D','C'].includes(o.trump))throw Error('invalid-observation');
 if(o.value?.pending)throw Error('pending-raise');
 const all=[...o.hand,...o.played,...(o.table?.cards||[])];
 if(all.some(c=>!deck.includes(c))||new Set(all).size!==all.length||!o.scores.every(n=>Number.isInteger(n)&&n>=0)||o.scores.length!==2||sum(o.played)!==o.scores[0]+o.scores[1])throw Error('incomplete-observation');
 const other=deck.filter(c=>!all.includes(c));
 if(other.length!==o.opponentCount||other.length>5||o.hand.length>5)throw Error('incomplete-observation');
 const hands=[];hands[o.player]=o.hand.slice();hands[1-o.player]=other;
 const table=o.table?{player:o.table.player,cards:o.table.cards.slice(),quintet:!!o.table.quintet}:null;
 if((o.phase==='response')!==!!table)throw Error('invalid-observation');
 if(table&&(![0,1].includes(table.player)||!table.cards.length||table.cards.some(c=>c.slice(-1)!==table.cards[0].slice(-1))))throw Error('invalid-observation');
 const sizes=hands.map((h,i)=>h.length+(table?.player===i?table.cards.length:0));
 if(sizes[0]!==sizes[1]||sizes.some(n=>n>5))throw Error('incomplete-observation');
 return {hands,scores:o.scores.slice(),leader:o.leader,table};
}
function solveEndgame(observation,{maxNodes=150000,maxMs=250,preferAction,onCandidate}={}){
 const start=Date.now(),memo=new Map();let nodes=0;
 const report=(status,extra={})=>({status,...extra,nodes,elapsedMs:Date.now()-start});
 let initial;try{initial=reconstruct(observation);}catch(e){return report('unavailable',{reason:e.message});}
 const root=observation.player,trump=observation.trump,site=observation.site;
 function actor(s){return s.table?1-s.table.player:s.leader;}
 function actions(s){
  const p=actor(s),hand=s.hands[p],other=s.hands[1-p];
  // An optional out-of-turn announcement before a lead has an unverified
  // scheduling priority. Never label a search through that ambiguity exact.
  if(!s.table&&classifyHand(other,trump)==='quintet')throw Error('special-priority');
  if(s.hands.some(h=>classifyHand(h,trump)==='trio'))throw Error('special-priority');
  const out=[];
  if(!s.table){for(const cards of subsets(hand))if(cards.length<=other.length&&cards.every(c=>c.slice(-1)===cards[0].slice(-1)))out.push({type:'lead',player:p,cards});}
  else {
   if(!s.table.quintet&&classifyHand(hand,trump)==='quintet')out.push({type:'quintet',player:p,cards:hand.slice()});
   for(const cards of subsets(hand,s.table.cards.length)){
    if(site==='arena')out.push({type:'play',player:p,cards});
    else {if(cover(s.table.cards,cards,trump)!==null)out.push({type:'beat',player:p,cards});out.push({type:'give',player:p,cards});}
   }
  }
  return out;
 }
 function apply(s,a){
  const n={hands:s.hands.map(h=>h.slice()),scores:s.scores.slice(),leader:s.leader,table:s.table};
  n.hands[a.player]=n.hands[a.player].filter(c=>!a.cards.includes(c));
  if(a.type==='lead'||a.type==='quintet'){
   if(a.type==='quintet'&&s.table)n.hands[s.table.player].push(...s.table.cards);
   n.table={player:a.player,cards:a.cards,quintet:a.type==='quintet'};
  }else{
   const win=a.type!=='give'&&cover(s.table.cards,a.cards,trump)!==null;
   n.leader=win?a.player:s.table.player;n.scores[n.leader]+=sum([...s.table.cards,...a.cards]);n.table=null;
  }
  return n;
 }
 function search(s){
  nodes++;if(nodes>maxNodes||Date.now()-start>=maxMs)throw Error('budget');
  if(!s.table&&s.hands.every(h=>h.length===0)){
   const margin=s.scores[root]-s.scores[1-root],outcome=Math.sign(margin);
   // Keep win/draw/loss lexicographically primary; among equal outcomes,
   // maximize the captured point margin. A 1000-point tier safely exceeds
   // the maximum possible 120-point swing in a 36-card deal.
   return outcome*1000+margin;
  }
  const key=JSON.stringify([s.hands.map(h=>h.slice().sort()),s.scores,s.leader,s.table&&[s.table.player,s.table.cards.slice().sort(),s.table.quintet]]);
  if(memo.has(key))return memo.get(key);
  const maximizing=actor(s)===root,available=actions(s);if(!available.length)throw Error('no-actions');
  let value=maximizing?-2000:2000;
  for(const a of available){const v=search(apply(s,a));value=maximizing?Math.max(value,v):Math.min(value,v);if(value===(maximizing?1120:-1120))break;}
  memo.set(key,value);return value;
 }
 try{
  if(actor(initial)!==root)return report('unavailable',{reason:'not-current-player'});
  let best=-2000,action=null;
  // Order only breaks ties between identical proven outcomes. It cannot
  // replace a proven win with a draw or a loss to save a high card.
  const ordered=actions(initial).sort((a,b)=>(preferAction?.(a,b) ?? 0)||scoreAction(observation,b)-scoreAction(observation,a));
  for(const candidate of ordered){
   const value=search(apply(initial,candidate)),outcome=Math.sign(value);
   onCandidate?.({action:candidate,outcome,pointMargin:value-outcome*1000});
   if(value>best){best=value;action=candidate;}if(best===1120)break;
  }
  if(!action)return report('unavailable',{reason:'no-actions'});
  const outcome=Math.sign(best),pointMargin=best-outcome*1000;
  return report('exact',{action,outcome,pointMargin,scope:'card-play-then-points-with-fixed-round-value'});
 }catch(e){return report(e.message==='budget'?'limited':'unavailable',{reason:e.message});}
}
module.exports={solveEndgame,reconstruct};
