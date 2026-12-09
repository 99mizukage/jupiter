'use strict';
const {classifyHand}=require('./combinations.cjs');
const ranks=['6','7','8','9','J','Q','K','10','A'];
const suit=c=>c.slice(-1);
const points=c=>({A:11,'10':10,K:4,Q:3,J:2}[c.slice(0,-1)]||0);
const beats=(a,b,trump)=>(suit(a)===suit(b)&&ranks.indexOf(a.slice(0,-1))>ranks.indexOf(b.slice(0,-1)))||(suit(a)===trump&&suit(b)!==trump);
function cover(attack,response,trump){
 if(!attack.length)return [];
 for(let i=0;i<response.length;i++){
  if(!beats(response[i],attack[0],trump))continue;
  const rest=cover(attack.slice(1),response.filter((_,j)=>j!==i),trump);
  if(rest!==null)return [{attack:attack[0],response:response[i]},...rest];
 }
 return null;
}
// The defender's already-led cards and remaining hand form ONE response.
// Inputs are copied, so resolving a trick cannot mutate the observed state.
function resolveQuintet({attack,defenderHand,defenderPlaced=[],trump}){
 if(classifyHand(attack,trump)!=='quintet')throw new Error('Expected five non-trump cards of one suit');
 if(!Array.isArray(defenderHand)||!Array.isArray(defenderPlaced))throw new Error('Invalid defender cards');
 const response=[...defenderPlaced,...defenderHand];
 const combination=classifyHand(response,trump);
 if(response.length!==5)throw new Error('Short defender hand rule is not confirmed');
 if(new Set([...attack,...response]).size!==10)throw new Error('Cards overlap');
 if(combination==='trio')return {status:'unresolved',reason:'simultaneous-special-priority'};
 const pairs=cover(attack,response,trump);
 const winner=pairs===null?'initiator':'defender';
 const captured=[...attack,...response];
 return {status:'resolved',winner,captured,points:captured.reduce((n,c)=>n+points(c),0),cover:pairs};
}
module.exports={resolveQuintet,cover};
