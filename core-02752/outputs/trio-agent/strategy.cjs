'use strict';
const {cover}=require('./quintet.cjs');
const ranks=['6','7','8','9','J','Q','K','10','A'];
const points=c=>({A:11,'10':10,K:4,Q:3,J:2}[c.slice(0,-1)]||0);
const sum=cs=>cs.reduce((n,c)=>n+points(c),0);
function resourceCost(cards,trump,stockCount,observation){
 const future=0.65+0.35*Math.min(26,Math.max(0,stockCount||0))/26;
 const known=new Set([...(observation?.hand||[]),...(observation?.played||[]),...(observation?.table?.cards||[])]);
 return cards.reduce((n,c)=>{let rank=ranks.indexOf(c.slice(0,-1));const suit=c.slice(-1);
  // Collapse gaps only when every intervening card is publicly accounted for.
  // Unknown cards, including the open stock trump, retain their separating power.
  if(observation)while(rank>0&&known.has(ranks[rank-1]+suit))rank--;
  return n+rank*0.7+points(ranks[rank]+suit)*0.15+(c.endsWith(trump)?(8+rank*1.2)*future:0);},0);
}
function isBeating(o,a){return !!o.table&&a.cards&&cover(o.table.cards,a.cards,o.trump)!==null;}
function scoreAction(o,a){
 if(a.type==='accept')return 10000;
 if(a.type==='quintet')return 100;
 const cards=a.cards||[],cost=resourceCost(cards,o.trump,o.stockCount);
 if(o.table&&['play','beat','give'].includes(a.type)){
  const win=a.type!=='give'&&isBeating(o,a);
  // A winning response transfers every captured point to us, including points
  // printed on our response cards. Count those points fully before using
  // resource cost to choose among otherwise close actions.
  return win?sum(o.table.cards)+sum(cards)+1.5-resourceCost(cards,o.trump,o.stockCount,o):-sum(o.table.cards)-sum(cards)-cost*0.65;
 }
 return -cost+(cards.length-1)*2;
}
function chooseSimple(o,moves){
 // Without a lookahead justification the baseline does not deliberately
 // surrender a fully beating set. Search agents still evaluate that action.
 const preferred=moves.filter(a=>!(a.type==='give'&&isBeating(o,a)));
 const candidates=preferred.length?preferred:moves;
 return candidates.map(a=>({a,score:scoreAction(o,a)})).sort((a,b)=>b.score-a.score)[0].a;
}
module.exports={resourceCost,scoreAction,chooseSimple};
