'use strict';
// 0.2.74 (owner, 11.12.2026; match m7 deal 12, Trio-Autopsy-2026-12-11/LAST-DEAL-m7.md): a lead of k cards with
// 2 < stock <= 2k empties the stock, and the trick loser draws the open trump last. The play-out check lets the opponent answer
// like the network, which never loses a trick on purpose to take the open trump. A person who counts the cards does: at 10:9 the
// pilot led QC 7C at stock 4 (90 % by its play-outs), he gave 10H 7H, drew 10S and took the deal with AS 10S 9S; every other lead won.
// As at stock 2 since 0.2.68 (arena-last-draw.cjs countingLeadValues: 0.54 share of such people on 474 leads), an exhausting
// lead is valued half by the play-out (the opponent as in the play-out check) and half by a counting opponent: he knows his hand,
// the played cards and the open trump, picks the answer that is best for him on average over what he cannot see (our hand and the
// stock), and the deal is then solved exactly. Other leads keep their play-out value; all leads are valued on the same worlds.
// Runs only when the lead chosen so far is exhausting; switches by the rule of the response reviews (3 pp, 1.64 standard errors).
const S = require('../outputs/trio-agent/simulator.cjs');
const {sampleWorld, observationSeed} = require('../outputs/trio-agent/midgame.cjs');
const {playout, playoutStep, choosePlayoutMove} = require('./arena-playout.cjs');
const {solveTail} = require('./arena-endgame-fast.cjs');

const isExhausting = (o, action) => o.stockCount > 2 && o.stockCount <= 2 * action.cards.length;
function subsets(cards, k, from = 0, head = [], out = []) {
  if (head.length === k) { out.push(head); return out; }
  for (let i = from; i <= cards.length - (k - head.length); i++) subsets(cards, k, i + 1, [...head, cards[i]], out);
  return out;
}
// [outcome -1..1, card-point margin] for player 0 once the stock is empty; null when it cannot be solved exactly.
function endValue(state, cache) {
  if (state.phase === 'finished') return [state.result.winner === null ? 0 : state.result.winner === 0 ? 1 : -1, state.scores[0] - state.scores[1]];
  if (state.phase !== 'lead' || state.stock.length) return null;
  const key = [state.leader, state.scores, ...state.hands.map(hand => hand.slice().sort().join())].join('|');
  if (!cache.has(key)) { const r = solveTail(state, 0); cache.set(key, r.status === 'exact' ? [r.outcome, r.pointMargin] : null); }
  return cache.get(key);
}
// Our result (0..1) after an exhausting lead when the opponent counts the cards; null when the world cannot be solved.
function countingValue(world, lead, cache, deadline) {
  const led = playoutStep(world, {...lead, player: 0});
  const hidden = [...led.hands[0], ...world.stock.slice(0, -1)], openTrump = world.stock[world.stock.length - 1], half = world.stock.length / 2;
  let best = null;
  for (const answer of S.legalActions(led, 1).filter(move => move.type === 'play')) {
    if (Date.now() >= deadline) return null;
    const next = playoutStep(led, {...answer, player: 1}), actual = endValue(next, cache);
    if (!actual) return null;
    let guess = actual;
    if (next.phase !== 'finished') {
      // What he expects: his draws are any of the cards he has not seen (the winner draws first; the loser gets the open trump).
      const heWins = next.leader === 1, kept = led.hands[1].filter(card => !answer.cards.includes(card)), sums = [0, 0];
      let n = 0;
      for (const his of subsets(hidden, heWins ? half : half - 1)) {
        const ours = hidden.filter(card => !his.includes(card));
        const v = endValue({...next, hands: [heWins ? [...ours, openTrump] : ours, heWins ? [...kept, ...his] : [...kept, ...his, openTrump]]}, cache);
        if (v) { sums[0] += v[0]; sums[1] += v[1]; n++; }
      }
      if (n) guess = [sums[0] / n, sums[1] / n];
    }
    if (!best || guess[0] < best.guess[0] - 1e-9 || guess[0] < best.guess[0] + 1e-9 && guess[1] < best.guess[1]) best = {guess, actual};
  }
  return best ? (1 + best.actual[0]) / 2 : null;
}

function reviewExhaustingLead(observation, legal, current, trace, policy, {maxMs = 1500, minWorlds = 32, maxWorlds = 128} = {}) {
  const same = (a, b) => a.cards.length === b.cards.length && a.cards.every(card => b.cards.includes(card));
  const index = legal.findIndex(action => same(action, current));
  if (index < 0 || legal.length < 2 || !observation.openTrump || !isExhausting(observation, current)) return current;
  const started = Date.now(), deadline = started + maxMs, view = {...observation, value: {agreed: 1, lastProposer: null, pending: null}};
  const rng = S.random(observationSeed(view) ^ 0xe7a), cache = new Map(), evidence = [], counted = legal.map(() => 0), played = legal.map(() => 0);
  const exhausting = legal.map(action => isExhausting(observation, action));
  let rejected = 0, reason = null;
  try {
    while (evidence.length < maxWorlds && rejected <= maxWorlds) {
      if (Date.now() >= deadline) { reason = 'budget'; break; }
      const world = sampleWorld(view, rng), values = [], plain = [], count = [];
      let ok = true;
      for (const [i, action] of legal.entries()) {
        const r = playout(playoutStep(world, {...action, player: 0}), 0, policy);
        const k = exhausting[i] ? countingValue(world, action, cache, deadline) : null;
        if (!r || (exhausting[i] && k === null)) { ok = false; break; }
        plain.push(r.win); count.push(k);
        values.push(exhausting[i] ? (r.win + k) / 2 : r.win);
      }
      if (!ok) { if (Date.now() >= deadline) { reason = 'budget'; break; } rejected++; continue; }
      evidence.push(values);
      plain.forEach((v, i) => { played[i] += v; counted[i] += count[i] ?? 0; });
    }
  } catch (error) {
    if (trace) trace.exhaustingCounting = {status: 'unavailable', reason: String(error?.message || error), elapsedMs: Date.now() - started};
    return current;
  }
  const worlds = evidence.length;
  if (worlds < minWorlds) {
    if (trace) trace.exhaustingCounting = {status: 'limited', reason: reason || 'worlds', worlds, rejected, elapsedMs: Date.now() - started};
    return current;
  }
  const means = legal.map((_, i) => evidence.reduce((s, e) => s + e[i], 0) / worlds);
  const pick = choosePlayoutMove({means, pointMeans: legal.map(() => 0), evidence, worlds}, index);
  const round = x => Math.round(x * 1000) / 1000;
  if (trace) {
    trace.exhaustingCounting = {status: 'estimated', worlds, rejected, elapsedMs: Date.now() - started, actions: legal.map(action => action.cards),
      values: means.map(round), playouts: played.map(v => round(v / worlds)), counting: counted.map((v, i) => exhausting[i] ? round(v / worlds) : null),
      current: current.cards, best: legal[pick.best].cards, gain: round(pick.gain), se: round(pick.se), changed: pick.changed};
    if (pick.changed) trace.method = 'exhausting-counting-review';
  }
  return legal[pick.index];
}

module.exports = {reviewExhaustingLead, countingValue, isExhausting};
