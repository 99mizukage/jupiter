'use strict';
// Harbor copy of arena-endgame-fast.cjs (the pilot 0.2.77 file, one change marked «Harbor»): the answering player may also give a
// set that beats the whole lead. Used by harbor-give.cjs (experiment, 13.12.2026). Checked against solveEndgame({site: 'harbor'}).
// 0.2.51: exact end of a deal at empty stock for play-outs, on bitmasks. Same game tree and the same result as
// outputs/trio-agent/endgame.cjs solveEndgame (minimax of the final point margin; the win/draw/loss outcome is its sign),
// but the state key is an integer, hands are masks over the at most 15 cards still in play, and the value of a state is
// the margin still to be captured, so positions reached with different past scores share one memo entry.
// Arena rules only: a response of k cards wins the trick when it covers every led card (outputs/trio-agent/quintet.cjs
// cover); a lead is any same-suit set no larger than the opponent's hand. Hands with a five-card combination are left to
// the caller (status 'unavailable'), exactly where solveEndgame refuses ('special-priority').
const {classifyHand} = require('../outputs/trio-agent/combinations.cjs');

const RANKS = ['6', '7', '8', '9', 'J', 'Q', 'K', '10', 'A'];
const POINTS = {A: 11, '10': 10, K: 4, Q: 3, J: 2};
const BUDGET = Symbol('budget');
// 0.2.64: memo key with two bits per card (in hand 0, in hand 1, on the table, gone) and the leader: a small integer.
const SPREAD = (() => { const t = new Int32Array(32768); for (let m = 0; m < 32768; m++) { let s = 0; for (let i = 0; i < 15; i++) if (m & (1 << i)) s |= 1 << (2 * i); t[m] = s; } return t; })();
// 0.2.64: constant-time bit count (masks have at most 15 bits).
const popcount = m => { m -= (m >>> 1) & 0x55555555; m = (m & 0x33333333) + ((m >>> 2) & 0x33333333); return (((m + (m >>> 4)) & 0x0F0F0F0F) * 0x01010101) >>> 24; };

// state: {hands: [cards0, cards1], table: {player, cards}|null, leader, scores: [s0, s1], trump} with an empty stock.
// Returns the outcome and the final margin for `me` under perfect play by piloth players.
function solveTail(state, me, {maxNodes = 400000} = {}) {
  const {trump} = state;
  if (state.hands.some(hand => classifyHand(hand, trump) !== null)) return {status: 'unavailable', reason: 'special-priority'};
  if (state.table?.quintet) return {status: 'unavailable', reason: 'quintet-table'};
  const cards = [...state.hands[0], ...state.hands[1], ...(state.table ? state.table.cards : [])];
  if (cards.length > 15 || new Set(cards).size !== cards.length) return {status: 'unavailable', reason: 'invalid-state'};
  const n = cards.length, suit = [], rank = [], pts = [], isTrump = [];
  const suitMask = {S: 0, H: 0, D: 0, C: 0};
  cards.forEach((card, i) => {
    suit[i] = card.slice(-1); rank[i] = RANKS.indexOf(card.slice(0, -1)); pts[i] = POINTS[card.slice(0, -1)] || 0;
    isTrump[i] = suit[i] === trump; suitMask[suit[i]] |= 1 << i;
  });
  const index = new Map(cards.map((card, i) => [card, i]));
  const maskOf = list => list.reduce((m, card) => m | (1 << index.get(card)), 0);
  const beats = (a, b) => (suit[a] === suit[b] && rank[a] > rank[b]) || (isTrump[a] && !isTrump[b]);
  const pointsOf = m => { let s = 0; while (m) { const low = m & -m; s += pts[31 - Math.clz32(low)]; m ^= low; } return s; };
  const bits = m => { const out = []; for (let i = 0; i < n; i++) if (m & (1 << i)) out.push(i); return out; };
  const coverMemo = new Map();
  // Every led card must be beaten by a different response card (complete backtracking, as in cover()).
  const covers = (attack, response) => {
    const key = attack * 32768 + response;
    let hit = coverMemo.get(key);
    if (hit !== undefined) return hit;
    const a = bits(attack), r = bits(response);
    const match = (i, used) => {
      if (i === a.length) return true;
      for (let j = 0; j < r.length; j++) if (!(used & (1 << j)) && beats(r[j], a[i]) && match(i + 1, used | (1 << j))) return true;
      return false;
    };
    hit = match(0, 0);
    coverMemo.set(key, hit);
    return hit;
  };
  const memo = new Map();
  let nodes = 0;
  // Margin still to be captured, from me's point of view. leader = who led the trick on the table, or who leads next.
  // 0.2.64: alpha-beta. A result strictly inside the window (a, b) is exact; a result <= a is an upper bound and a result
  // >= b a lower bound of the true value. The memo keeps the value with its kind (EXACT, LOWER, UPPER) as value * 4 + kind.
  const EXACT = 0, LOWER = 1, UPPER = 2;
  function value(h0, h1, leader, table, alpha, beta) {
    if (++nodes > maxNodes) throw BUDGET;
    if (table === 0 && h0 === 0 && h1 === 0) return 0;
    const key = (SPREAD[h0 | table] | (SPREAD[h1 | table] << 1)) * 2 + leader;
    const hit = memo.get(key);
    let a = alpha, b = beta;
    if (hit !== undefined) {
      const kind = ((hit % 4) + 4) % 4, v = (hit - kind) / 4;
      if (kind === EXACT) return v;
      if (kind === LOWER) { if (v >= b) return v; if (v > a) a = v; }
      else { if (v <= a) return v; if (v < b) b = v; }
    }
    let best;
    if (table === 0) {
      const hand = leader === 0 ? h0 : h1, room = popcount(leader === 0 ? h1 : h0);
      const max = leader === me;
      best = max ? -Infinity : Infinity;
      for (let sub = hand; sub > 0; sub = (sub - 1) & hand) {
        const low = sub & -sub, s = suit[31 - Math.clz32(low)];
        if ((sub & ~suitMask[s]) !== 0 || popcount(sub) > room) continue;
        const v = leader === 0 ? value(h0 & ~sub, h1, 0, sub, a, b) : value(h0, h1 & ~sub, 1, sub, a, b);
        if (max) { if (v > best) best = v; if (best > a) a = best; }
        else { if (v < best) best = v; if (best < b) b = best; }
        if (a >= b) break;
      }
      if (!Number.isFinite(best)) throw Error('no-actions');
    } else {
      const responder = 1 - leader, hand = responder === 0 ? h0 : h1, k = popcount(table);
      const max = responder === me, gained = pointsOf(table);
      best = max ? -Infinity : Infinity;
      for (let sub = hand; sub > 0; sub = (sub - 1) & hand) {
        if (popcount(sub) !== k) continue;
        // Harbor: a set that beats the whole lead may also be given (the leader takes the trick).
        const take = gained + pointsOf(sub);
        for (const winner of covers(table, sub) ? [responder, leader] : [leader]) {
          const g = winner === me ? take : -take;
          const v = g + (responder === 0 ? value(h0 & ~sub, h1, winner, 0, a - g, b - g) : value(h0, h1 & ~sub, winner, 0, a - g, b - g));
          if (max) { if (v > best) best = v; if (best > a) a = best; }
          else { if (v < best) best = v; if (best < b) b = best; }
          if (a >= b) break;
        }
        if (a >= b) break;
      }
      if (!Number.isFinite(best)) throw Error('no-actions');
    }
    memo.set(key, best * 4 + (best <= alpha ? UPPER : best >= beta ? LOWER : EXACT));
    return best;
  }
  const h0 = maskOf(state.hands[0]), h1 = maskOf(state.hands[1]);
  const table = state.table ? maskOf(state.table.cards) : 0;
  const leader = state.table ? state.table.player : state.leader;
  try {
    const future = value(h0, h1, leader, table, -Infinity, Infinity);
    const margin = state.scores[me] - state.scores[1 - me] + future;
    return {status: 'exact', outcome: Math.sign(margin), pointMargin: margin, nodes};
  } catch (e) {
    if (e === BUDGET) return {status: 'limited', reason: 'budget', nodes};
    return {status: 'unavailable', reason: e.message, nodes};
  }
}

module.exports = {solveTail};
