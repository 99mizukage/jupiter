'use strict';

const {planMidgame} = require('../outputs/trio-agent/midgame.cjs');
const {sum} = require('../outputs/trio-agent/simulator.cjs');

// 0.2.45 (owner rule, match m8 move 7; the 0.2.44 Q-net led a cheap 7H there, which no trigger checked): at stock 4
// every lead decides who draws the open trump — directly when it empties the stock, through who leads at stock 2 otherwise.
// Every such lead is checked by search, the cheap-lead shortcut of the controller included.
const nearLastDraw = observation => observation.stockCount > 2 && observation.stockCount <= 4 && Boolean(observation.openTrump);

function reviewLead(observation, legal, fallback, trace, limits = {}) {
  const trumps = fallback.cards.filter(card => card.endsWith(observation.trump)).length;
  const costly = trumps >= 2 || fallback.cards.length >= 2 && sum(fallback.cards) >= 15;
  const behavioralReview = observation.opponentEvidence && observation.stockCount <= 8;
  // 0.2.41 (owner rule, match m8 move 7): a lead of k cards with 2 < stock <= 2k empties the stock, and the trick
  // loser draws the open trump last. Always check such a lead by search (stock 2 has its own exact last-draw search).
  const exhausting = observation.stockCount > 2 && Boolean(observation.openTrump) && observation.stockCount <= 2 * fallback.cards.length;
  const near = nearLastDraw(observation);
  if ((!costly && !behavioralReview && !exhausting && !near) || observation.stockCount <= 0 || legal.length < 2) return fallback;
  if (trace && exhausting) trace.exhaustingLead = {stock: observation.stockCount, cards: fallback.cards.length, openTrump: observation.openTrump};
  if (trace && near && !exhausting) trace.nearLastDrawLead = {stock: observation.stockCount, cards: fallback.cards.length, openTrump: observation.openTrump};
  const view = {...observation, value: {agreed: 1, lastProposer: null, pending: null}};
  const answer = planMidgame(view, legal, {
    maxSamples: 256, minSamples: 64, maxMs: 2400, includeEvidence: true, ...limits // 0.2.40: ~3 s per turn incl. the raise check (0.2.39: 128 / 1600 ms; 0.2.38: 64 / 800 ms)
  });
  if (trace) trace.leadSearch = {...answer, evidence: undefined};
  if (answer.status !== 'estimated') return fallback;
  const index = answer.actions.findIndex(action => action.cards.length === fallback.cards.length &&
    action.cards.every(card => fallback.cards.includes(card)));
  if (index < 0) return fallback;
  const ranked = answer.actions.map((action, i) => ({action, score: answer.means[i]}))
    .sort((a, b) => b.score - a.score);
  // Require an improvement of at least two sampled outcomes, and 3 percentage points.
  if (ranked[0].score - answer.means[index] < Math.max(behavioralReview ? .07 : .03, 2 / answer.samples)) return fallback;
  if (trace) trace.method = 'sampled-lead-review';
  return ranked[0].action;
}

// 0.2.51 (decision audit 21.11.2026, Trio-Decision-Audit-QNet-2026-11-21): leads at stock 3–11 that do not empty the stock
// cost 6.6 ± 2.1 (Base continuation) and 6.8 ± 2.1 (Q-net continuation) percentage points of deal-win chance per decision.
// reviewLead() ran for only 154 of 490 such leads and its simple-player play-outs did not reduce the loss. Every lead at
// stock 3–11 is now checked by play-outs with the model for piloth sides and an exact end at empty stock
// (arena-playout.cjs), the method the audit measured with. Returns null when the check cannot run.
const {screenAndConfirm, choosePlayoutMove} = require('./arena-playout.cjs');
const midStockLead = observation => observation.stockCount > 2 && observation.stockCount <= 11 && Boolean(observation.openTrump);
const round = (x, d = 3) => Math.round(x * 10 ** d) / 10 ** d;

function playoutLeadReview(observation, legal, fallback, trace, policy, limits = {}) {
  const same = (a, b) => a.cards.length === b.cards.length && a.cards.every(card => b.cards.includes(card));
  const current = legal.findIndex(action => same(action, fallback));
  if (current < 0 || legal.length < 2) return null;
  const exhausting = observation.stockCount <= 2 * fallback.cards.length;
  if (trace && exhausting) trace.exhaustingLead = {stock: observation.stockCount, cards: fallback.cards.length, openTrump: observation.openTrump};
  if (trace && nearLastDraw(observation) && !exhausting) trace.nearLastDrawLead = {stock: observation.stockCount, cards: fallback.cards.length, openTrump: observation.openTrump};
  const view = {...observation, value: {agreed: 1, lastProposer: null, pending: null}};
  const result = screenAndConfirm(view, legal, current, policy, {maxMs: 2400, ...limits});
  if (result.status !== 'estimated') {
    if (trace) trace.leadPlayouts = {status: result.status, reason: result.reason, worlds: result.worlds ?? 0, elapsedMs: result.elapsedMs};
    return null;
  }
  const pick = (limits.choose || choosePlayoutMove)(result, result.kept.indexOf(current)); // 0.2.64 (T15): the switching rule
  const chosen = legal[result.kept[pick.index]];
  if (trace) {
    trace.leadPlayouts = {status: 'estimated', worlds: result.worlds, rejected: result.rejected, elapsedMs: result.elapsedMs,
      screen: result.screen && {worlds: result.screen.worlds, actions: legal.map(action => action.cards), means: result.screen.means.map(m => round(m))},
      actions: result.kept.map(i => legal[i].cards), gives: result.kept.map(i => legal[i].type === 'give'), means: result.means.map(m => round(m)), pointMeans: result.pointMeans.map(m => round(m, 1)),
      current: fallback.cards, best: legal[result.kept[pick.best]].cards, gain: round(pick.gain, 4), se: round(pick.se, 4), changed: pick.changed};
    if (pick.changed) trace.method = 'playout-lead-review';
  }
  return chosen;
}

module.exports = {reviewLead, nearLastDraw, midStockLead, playoutLeadReview};
