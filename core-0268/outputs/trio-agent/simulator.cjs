'use strict';
const {classifyHand}=require('./combinations.cjs');
const {cover}=require('./quintet.cjs');
const {resolveResponse}=require('./response.cjs');
const {drawAfterTrick}=require('./draw.cjs');
const V=require('./round-value.cjs');
const deck=['S','H','D','C'].flatMap(s=>['6','7','8','9','J','Q','K','10','A'].map(r=>r+s));
const points=c=>({A:11,'10':10,K:4,Q:3,J:2}[c.slice(0,-1)]||0);
const sum=cs=>cs.reduce((n,c)=>n+points(c),0);
const copy=x=>JSON.parse(JSON.stringify(x));
// Mulberry32 mixes nearby seeds before emitting the first value. The former
// LCG put the same card at the pilottom for many consecutive deal numbers.
function random(seed){let n=seed>>>0;return ()=>{n=(n+0x6D2B79F5)>>>0;let t=n;t=Math.imul(t^(t>>>15),t|1);t^=t+Math.imul(t^(t>>>7),t|61);return ((t^(t>>>14))>>>0)/4294967296;};}
function subsets(hand,n){const out=[];for(let mask=1;mask<1<<hand.length;mask++){const cards=hand.filter((_,i)=>mask&(1<<i));if(n===undefined||cards.length===n)out.push(cards);}return out;}
function end(s,winner,reason){s.phase='finished';s.result={winner,reason,matchPoints:winner===null?0:s.value.agreed};if(winner!==null)s.value=V.finishRound(s.value,winner,reason==='trio'?'trio':'normal-win');}
function special(s){const b=s.hands.map(h=>classifyHand(h,s.trump)==='trio');if(b[0]&&b[1]){s.phase='unresolved';s.issue='simultaneous-trio';}else if(b.some(Boolean))end(s,b[0]?0:1,'trio');}
function createDeal({seed=1,site='harbor',leader=0,orderedDeck,roundValue}={}){
 if(!['harbor','arena'].includes(site)||![0,1].includes(leader))throw Error('Invalid site or leader');
 const cards=orderedDeck?orderedDeck.slice():deck.slice();
 if(cards.length!==36||new Set(cards).size!==36||cards.some(c=>!deck.includes(c)))throw Error('Invalid deck');
 if(!orderedDeck){const rng=random(seed);for(let i=35;i>0;i--){const j=Math.floor(rng()*(i+1));[cards[i],cards[j]]=[cards[j],cards[i]];}}
 const hands=[[],[]];for(let i=0;i<10;i++)hands[i%2].push(cards.shift());
 const s={seed,site,leader,phase:'lead',hands,stock:cards,trump:cards.at(-1).slice(-1),openTrump:cards.at(-1),taken:[[],[]],scores:[0,0],table:null,value:V.createRoundValue(),result:null,events:[]};
 if(roundValue){V.validateRoundValue(roundValue);if(roundValue.pending!==null)throw Error('Cannot begin with a pending offer');s.value=copy(roundValue);}
 s.events.push({type:'deal',leader,trump:s.trump});special(s);assertState(s);return s;
}
function assertState(s){
 const cards=[...s.hands.flat(),...s.stock,...s.taken.flat(),...(s.table?.cards||[])];
 if(cards.length!==36||new Set(cards).size!==36||cards.some(c=>!deck.includes(c)))throw Error('Card conservation failed');
 if(s.hands.some(h=>h.length>5)||s.scores.some((n,i)=>n!==sum(s.taken[i])))throw Error('Hand or score invariant failed');
 if(sum(cards)!==120)throw Error('Point conservation failed');
 return true;
}
function observation(s,player){
 if(![0,1].includes(player))throw Error('Invalid player');
 return {player,site:s.site,phase:s.phase,leader:s.leader,hand:s.hands[player].slice(),opponentCount:s.hands[1-player].length,stockCount:s.stock.length,trump:s.trump,openTrump:s.stock.length?s.openTrump:null,scores:s.scores.slice(),played:s.taken.flat(),playedByPlayer:s.taken.map(cs=>cs.slice()),table:copy(s.table),value:copy(s.value)};
}
function legalActions(s,player){
 if(![0,1].includes(player))return [];
 if(['finished','unresolved'].includes(s.phase))return [];
 if(s.value.pending)return player===1-s.value.pending.player?[{type:'accept',player},{type:'refuse',player}]:[];
 const actions=[];
 if(classifyHand(s.hands[player],s.trump)==='quintet'&&(!s.table||(!s.table.quintet&&s.table.player!==player)))actions.push({type:'quintet',player,cards:s.hands[player].slice()});
 if(s.phase==='lead'&&player===s.leader){
  for(const cards of subsets(s.hands[player]))if(cards.length<=s.hands[1-player].length&&cards.every(c=>c.slice(-1)===cards[0].slice(-1)))actions.push({type:'lead',player,cards});
  // Prototype restriction: offer only between tricks on the player's turn.
  // The site's complete availability window has not yet been verified.
  if(s.value.agreed<6&&s.value.lastProposer!==player)actions.push({type:'raise',player});
 }
 if(s.phase==='response'&&player!==s.table.player){
  for(const cards of subsets(s.hands[player],s.table.cards.length)){
   if(s.site==='arena')actions.push({type:'play',player,cards});
   else {actions.push({type:'give',player,cards});if(cover(s.table.cards,cards,s.trump)!==null)actions.push({type:'beat',player,cards});}
  }
 }
 return actions;
}
function key(a){return JSON.stringify([a.type,a.player,[...(a.cards||[])].sort()]);}
function step(state,action){
 if(!legalActions(state,action.player).some(a=>key(a)===key(action)))throw Error('Illegal action');
 const s=copy(state);s.lastDecision=null;s.events.push({type:'action',action:copy(action)});
 const player=action.player;
 if(action.type==='raise')s.value=V.offerRaise(s.value,player);
 else if(action.type==='accept')s.value=V.acceptRaise(s.value,player);
 else if(action.type==='refuse'){
  s.value=V.refuseRaise(s.value,player);s.phase='finished';s.result=copy(s.value.result);
 }else if(action.type==='lead'||action.type==='quintet'){
  if(action.type==='quintet'&&s.table){s.hands[s.table.player].push(...s.table.cards);}
  s.hands[player]=s.hands[player].filter(c=>!action.cards.includes(c));
  s.table={player,cards:action.cards.slice(),quintet:action.type==='quintet'};s.phase='response';
 }else{
  const result=resolveResponse({lead:s.table.cards,response:action.cards,trump:s.trump,site:s.site,action:action.type});
  const winner=result.winner==='leader'?s.table.player:player;
  s.hands[player]=s.hands[player].filter(c=>!action.cards.includes(c));
  s.taken[winner].push(...result.captured);s.scores[winner]+=result.points;
  s.events.push({type:'trick',winner,cards:result.captured,points:result.points});s.table=null;s.leader=winner;
  const drawn=drawAfterTrick({hands:s.hands,stock:s.stock,winner});s.hands=drawn.hands;s.stock=drawn.stock;
  s.events.push({type:'draw',draws:drawn.draws,stock:s.stock.length});s.phase='lead';
  special(s);
  // User-confirmed: without a declaration, play ALL remaining hand cards.
  if(s.phase==='lead'&&s.hands.every(h=>h.length===0))end(s,s.scores[0]===s.scores[1]?null:s.scores[0]>s.scores[1]?0:1,s.scores[0]===s.scores[1]?'draw':'normal-win');
 }
 assertState(s);return s;
}
// Agents receive only their own observation and legal actions, never the stock
// order or the opponent's hand. These are baselines, not trained strategies.
function choose(obs,actions,kind='simple',rng=Math.random){
 const moves=actions.filter(a=>!['raise','refuse'].includes(a.type));
 if(!moves.length)throw Error('No playable action');
 if(kind==='random')return moves[Math.floor(rng()*moves.length)];
 return require('./strategy.cjs').chooseSimple(obs,moves);
}
function advance(s,kinds=['simple','random'],rng=Math.random){
 let player=s.value.pending?1-s.value.pending.player:s.table?1-s.table.player:s.leader;
 // Explicit prototype scheduling: offer an out-of-turn quintet before a
// new lead; simultaneous competing quintets remain an unresolved rule.
 if(s.phase==='lead'&&!s.value.pending){
  const piloth=s.hands.map(h=>classifyHand(h,s.trump)==='quintet');
  if(piloth.every(Boolean)){const u=copy(s);u.phase='unresolved';u.issue='simultaneous-quintet';return u;}
  if(piloth[1-player])player=1-player;
 }
 const obs=observation(s,player),available=legalActions(s,player);
 let action=choose(obs,available,kinds[player],rng),decision=null;
 if(['endgame','search','tail'].includes(kinds[player])){
  if(['search','tail'].includes(kinds[player])&&obs.stockCount>0){const {planMidgame}=require('./midgame.cjs');decision=planMidgame(obs,available,{exactTail:kinds[player]==='tail'&&obs.stockCount<=4});}
  else {const {solveEndgame}=require('./endgame.cjs');decision=solveEndgame(obs);}
  if(['exact','estimated'].includes(decision.status)){
   if(!available.some(a=>key(a)===key(decision.action)))throw Error('Solver returned an illegal action');
   action=decision.action;
  }
 }
 const next=step(s,action);
 if(decision){next.lastDecision={player,...decision};next.events.splice(s.events.length,0,{type:'decision',player,...decision});}
 else next.lastDecision=null;
 return next;
}
function runDeal(options={},kinds=['simple','random']){
 let state=createDeal(options);const history=[state],rng=random((options.seed||1)^0xabcdef);
 for(let i=0;!['finished','unresolved'].includes(state.phase);i++){
  if(i>=200)throw Error('Action limit exceeded');state=advance(state,kinds,rng);history.push(state);
 }
 return {state,history};
}
module.exports={deck,points,sum,random,createDeal,assertState,observation,legalActions,step,advance,runDeal};
