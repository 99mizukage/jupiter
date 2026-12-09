'use strict';
// Match flow to a target score over deals of the core's simulator; seeds 1..2000000000.
const S=require('../core/outputs/trio-agent/simulator.cjs');
const V=require('../core/outputs/trio-agent/round-value.cjs');
const copy=x=>JSON.parse(JSON.stringify(x));
function createMatch({target=11,seed=1,site='harbor',firstLeader=0,drawPolicy='carry'}={}){
 if(!Number.isInteger(target)||target<1||target>100||!Number.isInteger(seed)||seed<1||seed>2000000000||!['harbor','arena'].includes(site)||![0,1].includes(firstLeader)||!['pause','carry'].includes(drawPolicy))throw Error('Invalid match settings');
 return {target,seed,site,firstLeader,drawPolicy,scores:[0,0],round:1,phase:'active',winner:null,records:[],roundValue:V.createRoundValue()};
}
function dealOptions(m){
 if(m.phase!=='active')throw Error('Match is not ready for a deal');
 // Alternate first leader as an explicit prototype convention, not a claim
 // about either site's unverified first-lead rule.
 return {seed:((m.seed+m.round-2)%2147483647)+1,site:m.site,leader:(m.firstLeader+m.round-1)%2,roundValue:copy(m.roundValue)};
}
function completeRound(match,state){
 if(match.phase!=='active')throw Error('Round already settled or match stopped');
 const options=dealOptions(match);
 if(state.phase!=='finished'||!state.result||state.seed!==options.seed||state.site!==match.site)throw Error('Expected the current finished deal');
 S.assertState(state);
 const m=copy(match),result=state.result;
 if(result.winner===null){if(result.reason!=='draw'||state.scores[0]!==60||state.scores[1]!==60)throw Error('Invalid draw');}
 else {
  if(![0,1].includes(result.winner)||result.matchPoints!==state.value.agreed)throw Error('Invalid award');
  m.scores[result.winner]+=result.matchPoints;
 }
 m.records.push({round:m.round,seed:state.seed,leader:options.leader,winner:result.winner,reason:result.reason,cardScores:state.scores.slice(),value:state.value.agreed,awarded:result.winner===null?0:result.matchPoints,matchScores:m.scores.slice()});
 m.roundValue=V.createRoundValue();
 if(result.winner!==null&&m.scores[result.winner]>=m.target){m.phase='finished';m.winner=result.winner;}
 else if(result.winner===null&&m.drawPolicy==='pause')m.phase='draw-review';
 else {
  m.phase='between';
  // User confirmed carrying the agreed value. Carrying the last proposer
  // remains a prototype convention, separately labeled in the UI.
  if(result.winner===null)m.roundValue={agreed:state.value.agreed,lastProposer:state.value.lastProposer,pending:null};
 }
 return m;
}
function nextRound(m){if(m.phase!=='between')throw Error('Cannot start another round');return {...copy(m),round:m.round+1,phase:'active'};}
function runMatch(options={},limit=500){
 let m=createMatch(options);
 for(let i=0;i<limit;i++){
  const config=dealOptions(m);let state=S.createDeal(config);const rng=S.random(config.seed^0xabcd);
  for(let n=0;!['finished','unresolved'].includes(state.phase);n++){if(n>200)throw Error('Deal limit exceeded');state=S.advance(state,['simple','random'],rng);}
  if(state.phase==='unresolved')return {match:m,stopped:'unresolved',state};
  m=completeRound(m,state);
  if(m.phase!=='between')return {match:m,stopped:m.phase};
  m=nextRound(m);
 }
 return {match:m,stopped:'limit'};
}
module.exports={createMatch,dealOptions,completeRound,nextRound,runMatch};
