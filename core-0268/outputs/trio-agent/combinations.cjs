'use strict';
// Confirmed combination definitions only. Timing and interrupted-trick
// resolution belong to the simulator and are not assumed here.
const suits=['S','H','D','C'];
const ranks=['6','7','8','9','J','Q','K','10','A'];
const deck=new Set(suits.flatMap(s=>ranks.map(r=>r+s)));
function classifyHand(hand,trump){
 if(!Array.isArray(hand)||hand.length>5||hand.some(c=>!deck.has(c))||new Set(hand).size!==hand.length)throw new Error('Invalid hand');
 if(!suits.includes(trump))throw new Error('Invalid trump');
 if(hand.length!==5)return null;
 if(hand.every(c=>c.endsWith(trump)))return 'trio';
 if(hand.every(c=>c.slice(-1)===hand[0].slice(-1)))return 'quintet';
 return null;
}
module.exports={classifyHand};
