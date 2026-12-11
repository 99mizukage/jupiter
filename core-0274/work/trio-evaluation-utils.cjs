'use strict';
const {random}=require('../outputs/trio-agent/simulator.cjs');
const key=m=>[m.seed,m.firstLeader,m.seat].join(':');
function scenarios(c){return Array.from({length:c.groups},(_,i)=>[0,1].flatMap(firstLeader=>[0,1].map(seat=>({seed:c.start+i*64,firstLeader,seat})))).flat();}
function validate(matches,expected){if(matches.length>expected.length)throw Error('Too many matches');matches.forEach((m,i)=>{if(key(m)!==key(expected[i])||![0,1].includes(m.result.win)||m.result.issue||!Number.isFinite(m.result.score)||!Number.isFinite(m.result.opponentScore))throw Error('Invalid match '+i);});}
function interval(ds,c){
  if(!ds.length||!ds.every(Number.isFinite))throw Error('Invalid differences');
  const rng=random(c.bootstrapSeed),values=[];
  for(let i=0;i<c.bootstrapSamples;i++){let sum=0;for(let j=0;j<ds.length;j++)sum+=ds[Math.floor(rng()*ds.length)];values.push(sum/ds.length);}
  values.sort((a,b)=>a-b);const tail=c.familyAlpha/(2*c.candidates);
  return {delta:ds.reduce((a,b)=>a+b,0)/ds.length,simultaneousInterval:[values[Math.floor(values.length*tail)],values[Math.min(values.length-1,Math.ceil(values.length*(1-tail))-1)]]};
}
module.exports={scenarios,validate,interval};
