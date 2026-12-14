'use strict';

const S = require('../outputs/trio-agent/simulator.cjs');
const {classifyHand} = require('../outputs/trio-agent/combinations.cjs');
const {solveEndgame} = require('../outputs/trio-agent/endgame.cjs');
const {createRoundValue} = require('../outputs/trio-agent/round-value.cjs');
const {evidenceWeight} = require('../outputs/trio-agent/opponent-belief.cjs');
const {planMidgame} = require('../outputs/trio-agent/midgame.cjs');
const {playoutStep} = require('./arena-playout.cjs');
const {solveTail} = require('./arena-endgame-fast.cjs');

// 0.2.42: realistic value of each lead at stock 2. The opponent answers from his own cards (reply policy supplied by
// the controller: the Base model without reviews); after the trick the stock is empty, every card is known and the
// endgame is solved exactly for piloth sides. One exact endgame per world and lead (the all-seeing pass needs one per
// possible reply), so it fits the live budget. Returns null when the budget runs out before every world is done.
// 0.2.60 (owner, match m9 deal 10): if one of the opponent's answers completes his Trio, he plays it — a person sees
// his trumps and the open trump going to the trick loser. Such a world counts as a lost deal, not as a tie-break.
function realisticLeadValues(worldStates, ordered, reply, deadline, cache) {
  const totals = ordered.map(() => ({outcome: 0, margin: 0, weight: 0}));
  for (const {world, weight} of worldStates) {
    for (const [index, action] of ordered.entries()) {
      if (Date.now() >= deadline) return null;
      const next = S.step(world, action);
      let state = next;
      if (next.phase !== 'finished') {
        const trio = S.legalActions(next, 1).map(answer => S.step(next, answer))
          .find(after => after.result?.reason === 'trio' && after.result.winner === 1);
        if (trio) state = trio;
        else {
          const answer = reply(next);
          if (!answer) return null;
          state = S.step(next, answer);
        }
      }
      let outcome, margin;
      if (state.phase === 'finished') {
        outcome = state.result.winner === null ? 0 : state.result.winner === 0 ? 1 : -1;
        margin = state.scores[0] - state.scores[1];
      } else {
        if (state.phase !== 'lead' || state.stock.length) return null;
        const key = JSON.stringify([state.leader, state.scores, state.hands.map(hand => hand.slice().sort())]);
        let solved = cache.get(key);
        if (!solved) {
          const remaining = deadline - Date.now();
          if (remaining <= 0) return null;
          solved = solveEndgame(S.observation(state, state.leader), {maxMs: remaining});
          if (solved.status !== 'exact') return null;
          cache.set(key, solved);
        }
        const sign = state.leader === 0 ? 1 : -1;
        outcome = sign * solved.outcome;
        margin = sign * solved.pointMargin;
      }
      totals[index].outcome += weight * outcome;
      totals[index].margin += weight * margin;
      totals[index].weight += weight;
    }
  }
  return totals;
}

// 0.2.68: the value of each lead at stock 2 against an opponent who counts the cards. People often lose this trick on purpose
// to take the open trump; the network's answer above does not. He knows his hand, the played cards and the open trump. If he loses
// the trick he knows every card (exact end); if he takes it, his draw is any card he has not seen. He picks the best answer for him.
// On 474 leads with people (0.2.42-0.2.67) the results fit a 0.54 share of such opponents (95 % 0.40-0.65), so piloth values count equally
// (Trio-Series-Analysis-2026-12-07/lastdraw.cjs). Returns null when the budget runs out or a deal cannot be solved.
function countingLeadValues(worldStates, ordered, deadline) {
  const cache = new Map(), key = cards => cards.slice().sort().join();
  const end = state => { // [outcome, margin] for player 0
    if (state.phase === 'finished') return [state.result.winner === null ? 0 : state.result.winner === 0 ? 1 : -1, state.scores[0] - state.scores[1]];
    const id = [state.leader, state.scores, ...state.hands.map(key)].join('|');
    if (!cache.has(id)) {
      const solved = state.phase === 'lead' ? solveTail(state, 0) : null;
      cache.set(id, solved?.status === 'exact' ? [solved.outcome, solved.pointMargin] : null);
    }
    return cache.get(id);
  };
  const totals = ordered.map(() => 0);
  for (const {world, weight} of worldStates) for (const [index, action] of ordered.entries()) {
    const led = playoutStep(world, {...action, player: 0}), unseen = [...led.hands[0], world.stock[0]];
    let best = null;
    for (const answer of S.legalActions(led, 1).filter(move => move.type === 'play')) {
      if (Date.now() >= deadline) return null;
      const next = playoutStep(led, {...answer, player: 1}), actual = end(next);
      const guesses = next.leader === 0 ? [actual] : unseen.map(card => end(playoutStep(
        {...led, hands: [unseen.filter(other => other !== card), led.hands[1]], stock: [card, world.openTrump]}, {...answer, player: 1})));
      if (!actual || guesses.includes(null)) return null;
      const value = [0, 1].map(i => guesses.reduce((sum, guess) => sum + guess[i], 0) / guesses.length);
      if (!best || value[0] < best.value[0] - 1e-9 || value[0] < best.value[0] + 1e-9 && value[1] < best.value[1]) best = {value, actual};
    }
    if (!best) return null;
    totals[index] += weight * best.actual[0];
  }
  return totals;
}

function chooseLastDraw(observation, legal, fallback, maxMs = 160, trace, {reply, sampled = {maxMs: 900, maxSamples: 256}} = {}) {
  const {openTrump, trump, hand, table, played, playedByPlayer, opponentCount, scores} = observation;
  const leading = observation.phase === 'lead';
  if ((!leading && observation.phase !== 'response') || observation.stockCount !== 2 ||
      !S.deck.includes(openTrump) || !openTrump.endsWith(trump) ||
      !playedByPlayer || !played || (!leading && (!table || table.quintet)) || legal.length < 2) return fallback;

  const tableCards = table?.cards ?? [];
  const known = [openTrump, ...hand, ...played, ...tableCards];
  const unknown = S.deck.filter(card => !known.includes(card));
  if (new Set(known).size !== known.length || known.some(card => !S.deck.includes(card)) ||
      unknown.length !== opponentCount + 1) return fallback;
  const deadline = Date.now() + maxMs;
  const ordered = [fallback, ...legal.filter(action => action !== fallback)];
  if (trace) trace.lastDraw = {status: 'incomplete', worlds: 0, possibleWorlds: unknown.length};
  if (maxMs <= 0) return fallback;
  const totals = ordered.map(() => ({outcome: 0, margin: 0, trioLoss: 0}));
  const branches = ordered.map(() => []);
  const worldStates = [];
  let worlds = 0;

  // Each possible first draw fixes the opponent's remaining hand. The known
  // face-up card is always the second draw, which goes to the trick loser.
  for (const firstDraw of unknown) {
    const opponent = unknown.filter(card => card !== firstDraw);
    const special = classifyHand([...opponent, ...tableCards], trump);
    if (special === 'trio') continue;
    if (leading && special === 'quintet') return fallback;
    const weight = evidenceWeight(observation, opponent);
    const world = {
      seed: 0, site: observation.site, leader: leading ? 0 : 1, phase: observation.phase, hands: [hand, opponent],
      stock: [firstDraw, openTrump], trump, openTrump, taken: playedByPlayer, scores, table,
      value: createRoundValue(), events: [], result: null
    };
    worldStates.push({world, weight});
    for (const [index, action] of ordered.entries()) {
      const next = S.step(world, action);
      const replies = leading ? S.legalActions(next, 1) : [];
      const states = leading ? replies.map(reply => S.step(next, reply)) : [next];
      if (!states.length) return fallback;
      if (states.some(state => state.result?.reason === 'trio' && state.result.winner === 1)) totals[index].trioLoss += weight;
      branches[index].push({states, weight});
    }
    worlds++;
  }
  if (!worlds) return fallback;
  const cache = new Map();
  if (leading && reply) {
    // 0.2.42: decide the lead on the realistic values (opponent answers from his own cards, exact endgame after the
    // draw). On 252 real stock-2 leads this model predicted the actual results (53.8 % vs 55.6 % won), while the
    // all-seeing worst-reply model predicted 45.0 %; it is also about 7 times faster, so it completes in the budget.
    const realistic = realisticLeadValues(worldStates, ordered, reply, deadline, cache);
    if (realistic) {
      const counting = countingLeadValues(worldStates, ordered, deadline);
      const value = realistic.map((entry, index) => entry.outcome + (counting?.[index] ?? 0));
      let best = 0;
      for (let index = 1; index < realistic.length; index++) {
        const a = realistic[index], b = realistic[best];
        if (value[index] > value[best] + 1e-9 || value[index] > value[best] - 1e-9 && (totals[index].trioLoss < totals[best].trioLoss ||
            totals[index].trioLoss === totals[best].trioLoss && a.margin > b.margin)) best = index;
      }
      if (trace) trace.lastDraw = {status: 'realistic', chance: (1 + value[best] / (realistic[best].weight * (counting ? 2 : 1))) / 2, worlds, possibleWorlds: unknown.length, opponentModel: counting ? 'base-reply-takes-trio+card-counter' : 'own-cards-base-reply-takes-trio',
        weightedByOpponentEvidence: Boolean(observation.opponentEvidence),
        candidates: ordered.map((action, index) => ({action, outcomeSum: realistic[index].outcome, countingSum: counting?.[index],
          marginSum: realistic[index].margin, trioLossWeight: totals[index].trioLoss}))};
      return ordered[best];
    }
    if (trace) trace.lastDraw.realistic = 'budget';
  }

  const reviewWithinBudget = () => {
    const minTrio = Math.min(...totals.map(total => total.trioLoss));
    if (!leading && totals[0].trioLoss > minTrio) {
      const safer = ordered.filter((_, index) => totals[index].trioLoss === minTrio);
      safer.sort((a, b) => S.sum(a.cards) - S.sum(b.cards));
      if (trace) trace.lastDraw.status = 'trio-avoidance';
      return safer[0];
    }
    if (!leading) return fallback;
    const result = planMidgame({...observation, value: createRoundValue()}, ordered,
      {maxMs: sampled.maxMs, maxSamples: sampled.maxSamples, minSamples: 24, includeEvidence: true}); // 0.2.64 (T15): scaled; 0.2.40: 900 ms / 256
    if (trace) trace.lastDraw.sampled = {status: result.status, samples: result.samples, means: result.means};
    if (result.status !== 'estimated') return fallback;
    const best = result.means.indexOf(Math.max(...result.means));
    if (result.means[best] - result.means[0] < .12) return fallback;
    if (trace) trace.lastDraw.status = 'sampled';
    return result.actions[best];
  };
  if (trace) Object.assign(trace.lastDraw, {worlds, trioLossWeights: ordered.map((action, i) => ({action, weight: totals[i].trioLoss}))});
  // 0.2.41: evaluate world by world (every action for a world before the next world). If the budget runs out, decide on
  // the fully evaluated worlds when at least half are done, instead of discarding all exact work (the sampled fallback
  // misjudged real positions, e.g. match m10). Under CPU load the exact pass may need more than the budget.
  let completed = 0, partial = false;
  const worstFor = (states) => {
    let worst;
    for (const next of states) {
      let outcome;
      let margin;
      if (next.phase === 'finished') {
        outcome = next.result.winner === null ? 0 : next.result.winner === 0 ? 1 : -1;
        margin = next.scores[0] - next.scores[1];
      } else {
        if (next.phase !== 'lead' || next.stock.length) return 'unsupported';
        const key = JSON.stringify([next.leader, next.scores, next.hands.map(hand => hand.slice().sort())]);
        let answer = cache.get(key);
        if (!answer) {
          const remaining = deadline - Date.now();
          if (remaining <= 0) return 'budget';
          answer = solveEndgame(S.observation(next, next.leader), {maxMs: remaining});
          if (answer.status !== 'exact') return answer.reason === 'budget' || Date.now() >= deadline ? 'budget' : 'unsupported';
          cache.set(key, answer);
        }
        const sign = next.leader === 0 ? 1 : -1;
        outcome = sign * answer.outcome;
        margin = sign * answer.pointMargin;
      }
      if (!worst || outcome < worst.outcome || outcome === worst.outcome && margin < worst.margin) worst = {outcome, margin};
    }
    return worst;
  };
  for (let w = 0; w < worlds && !partial; w++) {
    const pending = [];
    for (let index = 0; index < branches.length; index++) {
      const worst = worstFor(branches[index][w].states);
      if (worst === 'unsupported') return reviewWithinBudget();
      if (worst === 'budget') { partial = true; break; }
      pending.push(worst);
    }
    if (partial) break;
    for (let index = 0; index < branches.length; index++) {
      totals[index].outcome += branches[index][w].weight * pending[index].outcome;
      totals[index].margin += branches[index][w].weight * pending[index].margin;
    }
    completed++;
  }
  if (partial && completed * 2 < worlds) return reviewWithinBudget();
  let best = 0;
  for (let index = 1; index < totals.length; index++) {
    const a = totals[index];
    const b = totals[best];
    if (a.outcome > b.outcome || a.outcome === b.outcome &&
        (a.trioLoss < b.trioLoss || a.trioLoss === b.trioLoss && a.margin > b.margin)) best = index;
  }
  if (trace) trace.lastDraw = {status: 'evaluated', worlds, possibleWorlds: unknown.length, completedWorlds: completed, partial,
    weightedByOpponentEvidence: Boolean(observation.opponentEvidence),
    candidates: ordered.map((action, index) => ({action, outcomeSum: totals[index].outcome,
      marginSum: totals[index].margin, trioLossWeight: totals[index].trioLoss}))};
  return ordered[best];
}

module.exports = {chooseLastDraw, realisticLeadValues, countingLeadValues};
