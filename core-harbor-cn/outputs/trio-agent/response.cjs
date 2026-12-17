'use strict';
const {classifyHand}=require('./combinations.cjs');
const {cover}=require('./quintet.cjs');
// Ordinary trick only. Special combinations are handled before this function.
function resolveResponse({lead,response,trump,site,action='play'}){
 if(!['arena','harbor'].includes(site))throw new Error('Explicit site required');
 if(!['play','give','beat'].includes(action))throw new Error('Unknown action');
 classifyHand(lead,trump);classifyHand(response,trump);
 if(!lead.length||lead.length!==response.length||lead.some(c=>c.slice(-1)!==lead[0].slice(-1)))throw new Error('Invalid trick');
 if(new Set([...lead,...response]).size!==lead.length+response.length)throw new Error('Repeated card');
 if(site==='arena'&&action!=='play')throw new Error('Arena uses card selection without separate response actions');
 const matching=cover(lead,response,trump);
 if(action==='beat'&&matching===null)throw new Error('Selected cards cannot beat the entire lead');
 const winner=action==='give'||matching===null?'leader':'responder';
 const captured=[...lead,...response];
 const points=c=>({A:11,'10':10,K:4,Q:3,J:2}[c.slice(0,-1)]||0);
 return {winner,points:captured.reduce((n,c)=>n+points(c),0),captured,canBeat:matching!==null};
}
module.exports={resolveResponse};
