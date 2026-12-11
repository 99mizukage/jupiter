'use strict';
const {classifyHand}=require('./combinations.cjs');
const {scoreAction}=require('./strategy.cjs');
const {evidenceWeight}=require('./opponent-belief.cjs');
const copy=x=>JSON.parse(JSON.stringify(x));
// Hypothetical worlds are generated from public observations only. The exposed
// trump is excluded from opponent samples and placed LAST in every stock.
function sampleWorld(o,rng){
 const S=require('./simulator.cjs');
 if(![0,1].includes(o.player)||!['harbor','arena'].includes(o.site)||!['lead','response'].includes(o.phase)||!Number.isInteger(o.stockCount)||o.stockCount<2||o.stockCount%2||o.value?.pending)throw Error('unsupported-observation');
 if(!o.openTrump||!S.deck.includes(o.openTrump)||o.openTrump.slice(-1)!==o.trump)throw Error('missing-open-trump');
 if(!Array.isArray(o.playedByPlayer)||o.playedByPlayer.length!==2||o.playedByPlayer.some((a,i)=>S.sum(a)!==o.scores[i]))throw Error('incomplete-history');
 const played=o.playedByPlayer.flat();
 if(JSON.stringify(played.slice().sort())!==JSON.stringify(o.played.slice().sort()))throw Error('incomplete-history');
 const known=[...o.hand,...played,...(o.table?.cards||[]),o.openTrump];
 if(known.some(c=>!S.deck.includes(c))||new Set(known).size!==known.length)throw Error('invalid-cards');
 const pool=S.deck.filter(c=>!known.includes(c));
 if(!Number.isInteger(o.opponentCount)||o.opponentCount<0||o.opponentCount>5||pool.length!==o.opponentCount+o.stockCount-1)throw Error('incomplete-observation');
 for(let attempt=0;attempt<100;attempt++){
  const shuffled=pool.slice();for(let i=shuffled.length-1;i>0;i--){const j=Math.floor(rng()*(i+1));[shuffled[i],shuffled[j]]=[shuffled[j],shuffled[i]];}
  const hands=[];hands[o.player]=o.hand.slice();hands[1-o.player]=shuffled.slice(0,o.opponentCount);
  const opponentBeforeLead=[...hands[1-o.player],...(o.table?.player===1-o.player?o.table.cards:[])];
  if(classifyHand(opponentBeforeLead,o.trump)==='trio')continue;
  if(o.opponentEvidence && rng()>evidenceWeight(o,hands[1-o.player]))continue;
  const state={seed:0,site:o.site,leader:o.leader,phase:o.phase,hands,stock:[...shuffled.slice(o.opponentCount),o.openTrump],trump:o.trump,openTrump:o.openTrump,taken:copy(o.playedByPlayer),scores:o.scores.slice(),table:copy(o.table),value:copy(o.value),result:null,events:[]};
  S.assertState(state);return state;
 }
 throw Error('no-consistent-sample');
}
function observationSeed(o){let n=2166136261;const text=JSON.stringify([o.player,o.site,o.leader,o.hand,o.played,o.table,o.stockCount,o.openTrump,o.scores]);for(let i=0;i<text.length;i++)n=Math.imul(n^text.charCodeAt(i),16777619)>>>0;return n;}
function planMidgame(o,legal,{maxMs=2000,maxSamples=128,minSamples=2,includeEvidence=false,seedSalt=0,exactTail=false,tailMaxNodes=150000,opponentActs=false,stopAfterSample}={}){
 const S=require('./simulator.cjs'),start=Date.now();let completed=0,rollouts=0,skipped=0;
 const actions=opponentActs?[null]:legal.filter(a=>a.player===o.player&&['lead','play','beat','give','quintet'].includes(a.type));
 let tailCalls=0,tailFailures=0;
 const report=(status,more={})=>({status,...more,samples:completed,rollouts,skipped,...(exactTail?{tailCalls,tailFailures}:{}),elapsedMs:Date.now()-start});
 if(!actions.length)return report('unavailable',{reason:'no-card-actions'});
 const rng=S.random(observationSeed(o)^seedSalt),sums=actions.map(()=>0),pointSums=actions.map(()=>0),evidence=[];let reason=null;
 try{
  for(let n=0;n<maxSamples;n++){
   if(Date.now()-start>=maxMs){reason='budget';break;}
   const world=sampleWorld(o,rng),seed=Math.floor(rng()*4294967296),values=[];
   let incomplete=false;const pointValues=[];
   for(const action of actions){
    if(Date.now()-start>=maxMs){reason='budget';incomplete=true;break;}
    let state=action?S.step(world,action):world,steps=0,tailValue=null,tailMargin=null;const rolloutRng=S.random(seed);
    // A mix of simple and random opponents, all acting on their own view.
    const kinds=['simple','simple'];if(n%4===3)kinds[1-o.player]='random';
    while(!['finished','unresolved'].includes(state.phase)){
     if(Date.now()-start>=maxMs){reason='budget';incomplete=true;break;}
     if(exactTail&&state.stock.length===0){
      const actor=state.table?1-state.table.player:state.leader;
      tailCalls++;
      const end=require('./endgame.cjs').solveEndgame(S.observation(state,actor),{maxNodes:tailMaxNodes,maxMs:Math.max(0,maxMs-(Date.now()-start))});
      if(end.status!=='exact'){tailFailures++;incomplete=true;skipped++;if(Date.now()-start>=maxMs)reason='budget';break;}
      tailValue=(1+(actor===o.player?end.outcome:-end.outcome))/2;
      tailMargin=actor===o.player?end.pointMargin:-end.pointMargin;break;
     }
     if(++steps>100)throw Error('rollout-limit');
     state.events=[];state=S.advance(state,kinds,rolloutRng);
    }
    if(incomplete)break;
    if(state.phase==='unresolved'){incomplete=true;skipped++;break;}
    rollouts++;values.push(tailValue!==null?tailValue:state.result.winner===null?0.5:state.result.winner===o.player?1:0);
    pointValues.push(tailValue!==null?tailMargin:state.scores[o.player]-state.scores[1-o.player]);
   }
   // Count a world only when EVERY candidate was evaluated; no first-move
   // advantage from a time budget expiring halfway through a batch.
   if(incomplete){if(reason==='budget')break;continue;}
   values.forEach((v,i)=>{sums[i]+=v;pointSums[i]+=pointValues[i];});
   if(includeEvidence||stopAfterSample)evidence.push(values);
   completed++;
   if(completed>=minSamples&&stopAfterSample?.(evidence,sums))break;
  }
 }catch(e){return report('unavailable',{reason:e.message});}
 if(completed<minSamples)return report('limited',{reason:reason||'insufficient-samples'});
 const highest=Math.max(...sums);
 // A one-sample difference is weak evidence in a tiny Monte Carlo batch.
 // Break these near-ties by final point margin, then retained resources.
 // This is a heuristic, not a statistical confidence test.
 const close=actions.map((a,i)=>({a,i})).filter(x=>sums[x.i]>=highest-1);
 close.sort((a,b)=>pointSums[b.i]-pointSums[a.i]||scoreAction(o,b.a)-scoreAction(o,a.a));const best=close[0].i;
 return report('estimated',{action:actions[best],sampleScore:sums[best]/completed,bestSampleScore:highest/completed,selection:'win-then-points-then-resources-within-one-sample',candidates:actions.length,limitReached:reason==='budget',scope:exactTail?'sampled-worlds-exact-tail-outcome-and-points':'sampled-win-rate-then-points-then-resources',...(includeEvidence?{actions,means:sums.map(v=>v/completed),pointMeans:pointSums.map(v=>v/completed),evidence}: {})});
}
module.exports={sampleWorld,observationSeed,planMidgame};
