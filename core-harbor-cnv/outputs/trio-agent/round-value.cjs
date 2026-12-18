'use strict';
// Match points awarded for a deal, distinct from card points (0..120).
// Pure state transitions: a finished deal cannot be settled twice.
function createRoundValue(){return {agreed:1,lastProposer:null,pending:null};}
function validate(s){
 if(s&&s.result)throw new Error('Deal already finished');
 if(!s||!Number.isInteger(s.agreed)||s.agreed<1||s.agreed>6)throw new Error('Invalid agreed value');
 if(s.agreed===1?s.lastProposer!==null:![0,1].includes(s.lastProposer))throw new Error('Invalid proposer history');
 if(s.pending!==null&&(!s.pending||![0,1].includes(s.pending.player)||s.pending.value!==s.agreed+1||s.agreed===6||s.pending.player===s.lastProposer))throw new Error('Invalid pending offer');
}
function offerRaise(state,player){
 validate(state);
 if(![0,1].includes(player))throw new Error('Invalid player');
 if(state.pending!==null)throw new Error('An offer is already pending');
 if(state.agreed===6)throw new Error('Maximum is six match points');
 if(player===state.lastProposer)throw new Error('Only the other player can propose the next raise');
 return {...state,pending:{player,value:state.agreed+1}};
}
function acceptRaise(state,player){
 validate(state);
 if(![0,1].includes(player)||state.pending===null||player===state.pending.player)throw new Error('Only the opponent can accept an offer');
 return {agreed:state.pending.value,lastProposer:state.pending.player,pending:null};
}
function refuseRaise(state,player){
 validate(state);
 if(![0,1].includes(player)||state.pending===null||player===state.pending.player)throw new Error('Only the opponent can refuse an offer');
 return {...state,pending:null,result:{winner:state.pending.player,matchPoints:state.agreed,reason:'raise-refused'}};
}
// Called by the rules engine after it has established a winner. This module
// does not itself decide whether 61 points or a combination ends the deal.
function finishRound(state,winner,reason){
 validate(state);
 if(![0,1].includes(winner)||!['normal-win','trio'].includes(reason))throw new Error('Invalid winner or reason');
 if(state.pending!==null)throw new Error('Priority of victory during an unanswered offer is not confirmed');
 return {...state,result:{winner,matchPoints:state.agreed,reason}};
}
module.exports={createRoundValue,offerRaise,acceptRaise,refuseRaise,finishRound,validateRoundValue:validate};
