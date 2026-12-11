'use strict';
const S=require('../outputs/trio-agent/simulator.cjs'),P=require('../outputs/trio-agent/midgame.cjs');
const ranks=['6','7','8','9','J','Q','K','10','A'];
// Explicit whitelist of public inputs. No world, seed or opponent hand features.
function features(o,a){
 const cards=a.cards||[],left=o.hand.filter(c=>!cards.includes(c)),trump=cs=>cs.filter(c=>c.endsWith(o.trump)).length;
 const x=[1,o.scores[o.player]/120,o.scores[1-o.player]/120,o.stockCount/26,o.opponentCount/5,o.phase==='response'?1:0,S.sum(o.table?.cards||[])/33,S.sum(cards)/33,cards.length/5,trump(cards)/5,S.sum(left)/55,trump(left)/5,left.length/5];
 for(const type of ['lead','beat','give','play','quintet','accept'])x.push(a.type===type?1:0);
 for(const rank of ranks)x.push(left.filter(c=>c.slice(0,-1)===rank).length/4);
 for(const suit of ['S','H','D','C'])x.push(left.filter(c=>c.endsWith(suit)).length/5);
 return x;
}
const sigmoid=z=>1/(1+Math.exp(-Math.max(-30,Math.min(30,z))));
// 0.2.51: 'trio-mlp-action-value-v1-compiled' is neural-policy compile(): the same network, same features, same scores.
const neural=model=>model.format==='trio-mlp-action-value-v1'||model.format==='trio-mlp-action-value-v1-compiled';
const predict=(model,x)=>model.format==='trio-mlp-action-value-v1-compiled'?model.predict(x):model.format==='trio-mlp-action-value-v1'?require('./neural-policy.cjs').predict(model,x):sigmoid(x.reduce((s,v,i)=>s+v*model.weights[i],0));
function train(rows,{epochs=30,rate=.03}={}){
 if(!rows.length)throw Error('No training rows');
 const model={format:'trio-linear-action-value-v1',weights:Array(rows[0].x.length).fill(0),epochs,rate};
 const rng=S.random(918271),order=rows.slice();
 for(let e=0;e<epochs;e++){
  for(let i=order.length-1;i>0;i--){const j=Math.floor(rng()*(i+1));[order[i],order[j]]=[order[j],order[i]];}
  for(const {x,y} of order){const error=y-predict(model,x);for(let j=0;j<x.length;j++)model.weights[j]+=rate*(error*x[j]-.0001*model.weights[j]);}
 }
 return model;
}
function choose(model,o,actions,onScores){
 const moves=actions.filter(a=>!['raise','refuse'].includes(a.type));
 if(!moves.length)throw Error('No action');
 const ranked=moves.map(a=>({a,p:predict(model,modelFeatures(model,o,a))})).sort((a,b)=>b.p-a.p);
 onScores?.(ranked.map(({a,p})=>({action:a,score:p})));
 return ranked[0].a;
}
function advance(state,seat,model,rng){
 const original=P.planMidgame,kinds=['endgame','endgame'];kinds[seat]='search';
 try{P.planMidgame=(o,actions)=>({status:'estimated',action:choose(model,o,actions),samples:0,scope:'learned-action-value'});return S.advance(state,kinds,rng);}
 finally{P.planMidgame=original;}
}
const modelFeatures=(model,o,a)=>model.format==='trio-mlp-action-value-v1-compiled'?require('./neural-policy.cjs').fastFeatures(o,a):neural(model)?require('./neural-policy.cjs').features(o,a):features(o,a);
module.exports={modelFeatures,features,predict,train,choose,advance};
