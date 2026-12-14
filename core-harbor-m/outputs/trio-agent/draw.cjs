'use strict';
const deck=new Set(['S','H','D','C'].flatMap(s=>['6','7','8','9','J','Q','K','10','A'].map(r=>r+s)));
// stock is in draw order, including the exposed trump as its LAST card.
// Call only after a resolved trick when the game is still ongoing.
// Equal hand sizes are required by the currently confirmed two-player rules.
function drawAfterTrick({hands,stock,winner}){
 if(!Array.isArray(hands)||hands.length!==2||hands.some(h=>!Array.isArray(h)||h.length>5)||hands[0].length!==hands[1].length)throw new Error('Expected two equal hands of at most five cards');
 if(!Array.isArray(stock)||stock.length%2!==0||![0,1].includes(winner))throw new Error('Invalid stock or winner');
 const all=[...hands[0],...hands[1],...stock];
 if(all.some(c=>!deck.has(c))||new Set(all).size!==all.length)throw new Error('Invalid or repeated cards');
 const nextHands=hands.map(h=>h.slice()),nextStock=stock.slice(),draws=[];
 while(nextStock.length&&nextHands[0].length<5){
  for(const player of [winner,1-winner]){
   const card=nextStock.shift();nextHands[player].push(card);draws.push({player,card});
  }
 }
 return {hands:nextHands,stock:nextStock,draws};
}
module.exports={drawAfterTrick};
