'use strict';
// Played-out deals of the records with the hidden cards filled in hindsight.
//
// A deal of a record is a list of our decisions (move events: the observation before our move and the move). Between two
// decisions exactly one trick is played: we lead and the opponent answers (case A), or the opponent has led and we answer
// (case B); the winner draws first, one card at a time, as drawAfterTrick. The opponent's cards of each trick follow from the
// growth of the two piles (case A) or from the table (case B), our draws from the growth of our hand.
//
// In a deal that reaches an empty stock every card the opponent will ever hold is known: A_k = unseen cards at decision k
// minus the cards we draw later. Which of them were in his hand at decision k and where the others lay in the stock is not:
// hindsightWorld() draws it uniformly among the arrangements consistent with everything that happened later (a card he plays
// in trick j was in his hand at k or was drawn after a trick before j). The true arrangement is one of them.
// Our own draws keep their stock positions; inside one draw step their order is unknown and drawn at random as well.
//
//   deals(record) -> [{round, result, steps, trumpOk, ...}]   played-out deals with a complete, consistent history
//   hindsightWorld(deal, k, rng) -> full state at decision k (hands of the two players, ordered stock with the open trump last)
//   replay(deal, k, world) -> checks that the recorded moves can be played on the world and reproduce our later hands,
//                             stocks and scores (the self-check of the reconstruction)
const path = require('path');
const CORE = path.join(__dirname, '..', 'core');
const S = require(path.join(CORE, 'outputs/trio-agent/simulator.cjs'));
const {playoutStep} = require(path.join(CORE, 'work/arena-playout.cjs'));

const minus = (a, b) => { const s = new Set(b); return a.filter(c => !s.has(c)); };
const sameSet = (a, b) => a.length === b.length && a.every(c => b.includes(c));
const pileOf = o => [...(o.playedByPlayer?.[0] ?? []), ...(o.playedByPlayer?.[1] ?? [])];

function results(events) {
  const r = new Map();
  for (const e of events) {
    if (e.type === 'hand-settlement' && e.result) r.set(e.round, {result: e.result, scores: r.get(e.round)?.scores ?? null, settled: true});
    if (e.type === 'hand-result' && ['win', 'loss', 'draw'].includes(e.result)) {
      const cur = r.get(e.round) ?? {};
      r.set(e.round, {result: cur.settled ? cur.result : e.result, scores: Array.isArray(e.scores) ? e.scores : cur.scores ?? null, settled: cur.settled});
    }
  }
  return r;
}

// One played-out deal or a reason why not.
function buildDeal(events, round, res) {
  const seen = new Set(), steps = [];
  events.forEach((e, i) => {
    if (e.type !== 'move' || e.round !== round || !e.observation || !Array.isArray(e.action?.cards)) return;
    const key = JSON.stringify([e.observation, e.action.cards]);
    if (seen.has(key)) return;
    seen.add(key);
    steps.push({index: i, o: e.observation, cards: e.action.cards, type: e.action.type, method: e.decision?.method ?? null, decision: e.decision ?? null});
  });
  if (!steps.length) return {skip: 'no-moves'};
  const o0 = steps[0].o, me = o0.player;
  if (me !== 0) return {skip: 'seat'};
  if (steps.some(s => !['lead', 'play'].includes(s.type) || s.o.table?.quintet || s.o.player !== me || s.o.trump !== o0.trump)) return {skip: 'special-move'};
  if (steps.some(s => (s.o.phase === 'lead') !== (s.type === 'lead'))) return {skip: 'phase'};
  const k0 = steps.findIndex(s => s.o.stockCount === 0);
  if (k0 < 0) return {skip: 'stock-not-empty'};
  const openTrump = steps.find(s => s.o.stockCount > 0)?.o.openTrump ?? null;
  if (steps.some(s => s.o.stockCount > 0 && s.o.openTrump !== openTrump)) return {skip: 'open-trump'};
  // tricks: the opponent's cards, the winner and our draws after each decision
  for (let k = 0; k < steps.length; k++) {
    const s = steps[k], o = s.o, next = steps[k + 1];
    const lead = o.phase === 'lead' ? s.cards : o.table?.cards;
    if (!Array.isArray(lead) || !lead.length) return {skip: 'lead'};
    if (o.phase === 'response' && s.cards.length !== lead.length) return {skip: 'response-size'};
    s.lead = lead;
    if (!next) { // the last recorded trick (the site may end a decided deal early): his answer is known only when it is his last cards
      const unseen = minus(S.deck, [...o.hand, ...pileOf(o), ...(o.table?.cards ?? [])]);
      s.opp = o.phase === 'lead' ? (unseen.length === lead.length ? unseen : null) : lead;
      s.winner = null;
      s.draws = [];
      continue;
    }
    const before = pileOf(o), after = pileOf(next.o), added = minus(after, before);
    if (minus(before, after).length) return {skip: 'pile-shrank'};
    const ours = o.phase === 'lead' ? s.cards : s.cards, theirs = o.phase === 'lead' ? minus(added, ours) : lead;
    if (!sameSet(added, [...ours, ...theirs.filter(c => !ours.includes(c))]) || added.length !== 2 * lead.length) return {skip: 'trick-cards'};
    s.opp = theirs;
    const toUs = added.every(c => next.o.playedByPlayer[0].includes(c)), toThem = added.every(c => next.o.playedByPlayer[1].includes(c));
    if (toUs === toThem) return {skip: 'trick-winner'};
    s.winner = toUs ? 0 : 1;
    // the next decision: our lead after our win, our answer to a new lead after theirs
    if ((s.winner === 0) !== (next.o.phase === 'lead')) return {skip: 'next-leader'};
    const kept = minus(o.hand, s.cards), drawn = minus(next.o.hand, kept);
    if (minus(kept, next.o.hand).length) return {skip: 'hand-lost-card'};
    const stockBefore = o.stockCount, perPlayer = Math.min(lead.length, stockBefore / 2);
    if (drawn.length !== perPlayer || next.o.stockCount !== stockBefore - 2 * perPlayer) return {skip: 'draw-count'};
    s.draws = drawn;
  }
  // the opponent's hand when the stock is empty, checked against his card count
  const z = steps[k0].o;
  const handAtZero = minus(S.deck, [...z.hand, ...pileOf(z), ...(z.table?.cards ?? [])]);
  if (handAtZero.length !== z.opponentCount) return {skip: 'zero-hand'};
  return {round, me, result: res?.result ?? null, finalScores: res?.scores ?? null, trump: o0.trump, openTrump, steps, k0, site: o0.site};
}

function deals(record) {
  const rs = results(record.events), out = [], skipped = {};
  for (const round of [...new Set(record.events.filter(e => e.type === 'move' && e.round != null).map(e => e.round))]) {
    const r = rs.get(round);
    if (!r) { skipped['no-result'] = (skipped['no-result'] || 0) + 1; continue; }
    const d = buildDeal(record.events, round, r);
    if (d.skip) { skipped[d.skip] = (skipped[d.skip] || 0) + 1; continue; }
    out.push({record: record.id, ...d});
  }
  return {deals: out, skipped};
}

// The full state at decision k with the opponent's hand and the stock order drawn in hindsight (drawWorld), redrawn until the
// recorded moves can be played on it (a drawn arrangement may give a player a five-card combination that did not happen).
function hindsightWorld(deal, k, rng, tries = 64) {
  for (let t = 0; t < tries; t++) { const w = drawWorld(deal, k, rng); if (!replay(deal, k, w)) return w; }
  return null;
}

// One arrangement drawn uniformly among those consistent with the later plays.
function drawWorld(deal, k, rng) {
  const {steps, openTrump, me} = deal, o = steps[k].o;
  if (!(o.stockCount > 0)) {
    const opp = minus(S.deck, [...o.hand, ...pileOf(o), ...(o.table?.cards ?? [])]);
    return state(o, opp, []);
  }
  const unseen = minus(S.deck, [...o.hand, ...pileOf(o), ...(o.table?.cards ?? []), openTrump]);
  // stock positions: who draws each one, from the recorded winners; our positions get our recorded draws
  const owner = [], ourCards = [];
  let left = o.stockCount;
  for (let j = k; j < steps.length && left > 0; j++) {
    const s = steps[j], per = Math.min(s.lead.length, left / 2);
    const mine = s.draws.slice();
    for (let i = mine.length - 1; i > 0; i--) { const r = Math.floor(rng() * (i + 1)); [mine[i], mine[r]] = [mine[r], mine[i]]; }
    for (let i = 0; i < per; i++) for (const p of [s.winner, 1 - s.winner]) {
      owner.push({player: p, after: j, card: p === me ? mine.shift() : null});
    }
    left -= 2 * per;
  }
  if (left !== 0 || owner.length !== o.stockCount) throw Error('stock-positions');
  const last = owner[owner.length - 1];
  if (last.player === me) { if (last.card !== openTrump) { const i = owner.findIndex(p => p.card === openTrump); if (i < 0) throw Error('open-trump-ours'); [owner[i].card, last.card] = [last.card, openTrump]; } }
  else last.card = openTrump;
  // the opponent's cards: in hand now or in one of his stock positions, each before the trick it is played in
  const playedIn = new Map();
  for (let j = k; j < steps.length; j++) for (const c of steps[j].opp ?? []) if (!playedIn.has(c)) playedIn.set(c, j);
  const fromNow = [...minus(unseen, owner.filter(p => p.player === me).map(p => p.card))];
  const slots = [...Array(o.opponentCount).fill(null).map(() => ({time: -1, hand: true})),
    ...owner.filter(p => p.player !== me && p.card === null).map(p => ({time: p.after, pos: p}))];
  if (fromNow.length !== slots.length) throw Error('opponent-count');
  const deadline = c => playedIn.has(c) ? playedIn.get(c) : Infinity;
  const order = fromNow.slice().sort((a, b) => deadline(a) - deadline(b));
  const free = slots.slice(), hand = [];
  for (const c of order) {
    const ok = free.filter(sl => sl.time < deadline(c));
    if (!ok.length) throw Error('no-consistent-slot');
    const sl = ok[Math.floor(rng() * ok.length)];
    free.splice(free.indexOf(sl), 1);
    if (sl.hand) hand.push(c); else sl.pos.card = c;
  }
  // the table at k: the opponent's lead is on it, not in his hand
  return state(o, hand, owner.map(p => p.card));
}

function state(o, opponentHand, stock) {
  const hands = [];
  hands[o.player] = o.hand.slice();
  hands[1 - o.player] = opponentHand.slice();
  return {seed: 0, site: o.site, leader: o.leader, phase: o.phase, hands, stock, trump: o.trump, openTrump: o.openTrump ?? null,
    taken: [o.playedByPlayer[0].slice(), o.playedByPlayer[1].slice()], scores: o.scores.slice(),
    table: o.table ? {...o.table, cards: o.table.cards.slice()} : null, value: {agreed: 1, lastProposer: null, pending: null}, result: null, events: []};
}

// The recorded moves from decision k on, in play order (the opponent's lead of trick j > k comes before our answer).
function actionsFrom(deal, k) {
  const {steps, me} = deal, list = [];
  for (let j = k; j < steps.length; j++) {
    const s = steps[j];
    if (s.o.phase === 'response' && j > k) list.push({player: 1 - me, type: 'lead', cards: s.lead, decision: j, before: true});
    list.push({player: me, type: s.o.phase === 'lead' ? 'lead' : 'play', cards: s.cards, decision: j});
    if (s.o.phase === 'lead' && s.opp) list.push({player: 1 - me, type: 'play', cards: s.opp, decision: j});
  }
  return list;
}

// Self-check: play the recorded moves on the world; our hands, stocks and scores at every later decision must match.
function replay(deal, k, world) {
  const {steps, me} = deal;
  let s = world;
  for (const a of actionsFrom(deal, k)) {
    if (a.player === me) {
      const o = steps[a.decision].o;
      if (!sameSet(s.hands[me], o.hand)) return 'our-hand@' + a.decision;
      if (s.stock.length !== o.stockCount) return 'stock@' + a.decision;
      if (s.scores[0] !== o.scores[0] || s.scores[1] !== o.scores[1]) return 'scores@' + a.decision;
    }
    if (s.phase === 'finished') return 'finished-early';
    if (!a.cards.every(c => s.hands[a.player].includes(c))) return 'card-not-in-hand@' + a.decision;
    const actor = s.table ? 1 - s.table.player : s.leader;
    if (actor !== a.player) return 'actor@' + a.decision;
    s = playoutStep(s, {player: a.player, type: a.type, cards: a.cards});
  }
  if (s.phase !== 'finished') return s.stock.length === 0 ? null : 'not-finished'; // the site may end a decided deal before the last trick
  if (deal.finalScores && (s.scores[0] !== deal.finalScores[0] || s.scores[1] !== deal.finalScores[1])) return 'final-scores';
  return null;
}

module.exports = {deals, hindsightWorld, drawWorld, replay, actionsFrom, state, minus, sameSet};
