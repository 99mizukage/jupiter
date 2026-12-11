(function(root){
 'use strict';
 function cardCode(image){const m=String(image).match(/\/(10|[6-9ajqk])([shdc])\.png(?:[?"')]|$)/i);return m?(m[1]+m[2]).toUpperCase():null;}
 function interpret(raw){
  const all=raw.cards.filter(c=>c.visible==='yes').map(c=>({...c,code:cardCode(c.image)}));
  const hand=all.filter(c=>c.owner==='player'&&c.loc==='hand'&&c.active==='yes');
  const table=all.filter(c=>c.owner==='opponent'&&c.loc==='middle'&&c.active==='yes');
  const pending=all.filter(c=>c.owner==='player'&&c.loc==='middle'&&c.active==='yes');
  if([...hand,...table,...pending].some(c=>!c.code))return {status:'unknown',message:'Не удалось распознать одну из открытых карт. Подсказки приостановлены.'};
  if(!hand.length)return {status:'idle',message:'Ожидаю раздачу. Открой игровой стол.'};
  if(!/^[SHDC]$/.test(raw.trump))return {status:'unknown',message:'Козырная масть пока не определена.'};
  const seen=Array.from(new Set(all.filter(c=>c.loc==='middle'&&c.active==='no'&&c.code).map(c=>c.code)));
  if(pending.length)return {status:'selected',message:'Карты выбраны. Ожидаю завершения хода.',hand,table,pending,seen,trump:raw.trump};
  if(!raw.ourTurn)return {status:'waiting',message:'Ход соперника — жду ответа.',hand,table,seen,trump:raw.trump};
  if(hand.length>5||table.length>hand.length||raw.opponentCount<1||raw.opponentCount>5)return {status:'transition',message:'Обновляются карты…'};
  const cards=[...hand,...table].map(c=>c.code);
  if(new Set(cards).size!==cards.length)return {status:'transition',message:'Обновляются карты…'};
  return {status:'ready',hand,table,seen:seen.filter(c=>!cards.includes(c)),trump:raw.trump,opponentCount:raw.opponentCount};
 }
 const api={cardCode,interpret};if(typeof module!=='undefined')module.exports=api;else root.TrioAdapter=api;
})(typeof globalThis!=='undefined'?globalThis:this);
