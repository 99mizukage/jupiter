'use strict';
// Experiment B (13.12.2026, owner: «надо добавить возможность давать бьющие карты… сравнить на GitHub… дает ли оно прирост»).
// On Harbor the answering player may GIVE a set that beats the whole lead: the leader takes the trick and draws first (at stock 2
// the answerer then gets the open trump). The pilot 0.2.77 plays by arena rules (a beating set always takes the trick) except the
// advisor's exact endgame at empty stock. chooseHarbor runs after the pilot's own choice and may replace it:
//  (1) stock 2, our lead: the pilot's stock-2 search again, his answers by Harbor rules (giving a beating set too, e.g. to take the open
//      trump or to complete a Trio) and the end by Harbor rules; network reply and card counter weigh equally, as in
//      arena-last-draw.cjs (0.2.68). Every possible first draw is counted, so the best lead is taken without a noise margin.
//  (2) stock 2, our answer: every answer, beating sets given too, over every possible first draw, the end by Harbor rules (exact).
//  (3) stock 4 or more, our answer when a set beats his lead: the pilot's answer against giving each beating set, by play-outs on shared
//      worlds (then piloth sides play the network by arena rules, the end at empty stock by Harbor rules); a give is taken from
//      +1 pp and one standard error (the pilot's T15 rule).
// The opponent of the play-outs never gives a beating set before the stock ends (the network's rules). Returns the pilot's move, a
// {type: 'give'} answer or another lead.
// Measured 13.12 (Experiments/Trio-HarborGive-2026-12-13, 1 024 matches against the same core without it): deals 50.87 % [50.61; 51.14].
// In the advisor since 0.7.3 (owner, 14.12.2026: «Да, собери»), on the hidden page after the pilot's move (calc.js). options.deadline
// (Date.now() ms) ends a check early; a check that does not finish leaves the pilot's move.
// cn2 (18.12.2026): the pilot is asked with options.give, so at stock 4 or more every beating answer is also a give candidate of its own
// answer check, on the same worlds and by the play-outs with the harbor network; check (3) runs only when that check did not.

const S = require('../outputs/trio-agent/simulator.cjs');
const {classifyHand} = require('../outputs/trio-agent/combinations.cjs');
const {cover} = require('../outputs/trio-agent/quintet.cjs');
const {drawAfterTrick} = require('../outputs/trio-agent/draw.cjs');
const {createRoundValue} = require('../outputs/trio-agent/round-value.cjs');
const {evidenceWeight} = require('../outputs/trio-agent/opponent-belief.cjs');
const {sampleWorld, observationSeed} = require('../outputs/trio-agent/midgame.cjs');
const {playoutStep, choosePlayoutMove} = require('./arena-playout.cjs');
const {solveTail} = require('./harbor-endgame-fast.cjs');

const beats = (state, cards) => cover(state.table.cards, cards, state.trump) !== null;

// The answer to the trick on the table in a arena world state; give: the leader takes even a beating set.
function answerStep(state, cards, give) {
  const player = 1 - state.table.player;
  if (!give || !beats(state, cards)) return playoutStep(state, {type: 'play', player, cards});
  const leader = state.table.player, hands = [state.hands[0].slice(), state.hands[1].slice()];
  hands[player] = hands[player].filter(card => !cards.includes(card));
  const captured = [...state.table.cards, ...cards], taken = state.taken.map(pile => pile.slice()), scores = state.scores.slice();
  taken[leader].push(...captured);
  scores[leader] += S.sum(captured);
  const drawn = drawAfterTrick({hands, stock: state.stock, winner: leader});
  const next = {...state, hands: drawn.hands, stock: drawn.stock, taken, scores, table: null, leader, phase: 'lead', result: null, events: []};
  const trio = next.hands.map(hand => classifyHand(hand, state.trump) === 'trio');
  if (trio[0] && trio[1]) return {...next, phase: 'unresolved', issue: 'simultaneous-trio'};
  if (trio[0] || trio[1]) return {...next, phase: 'finished', result: {winner: trio[0] ? 0 : 1, reason: 'trio'}};
  if (!next.hands[0].length && !next.hands[1].length)
    return {...next, phase: 'finished', result: {winner: scores[0] === scores[1] ? null : scores[0] > scores[1] ? 0 : 1, reason: 'normal-win'}};
  return next;
}

// Every answer of the player to move by Harbor rules: each set of the lead's size, a beating one also given.
const harborAnswers = state => S.legalActions(state, 1 - state.table.player).filter(move => move.type === 'play')
  .flatMap(move => beats(state, move.cards) ? [{cards: move.cards, give: false}, {cards: move.cards, give: true}] : [{cards: move.cards, give: false}]);

// [outcome, margin] for player 0 at the end of the deal or at empty stock (Harbor end); null: not solvable.
function makeEnd() {
  const cache = new Map(), key = cards => cards.slice().sort().join();
  return state => {
    if (state.phase === 'finished') return [state.result.winner === null ? 0 : state.result.winner === 0 ? 1 : -1, state.scores[0] - state.scores[1]];
    if (state.phase !== 'lead' || state.stock.length) return null;
    const id = [state.leader, state.scores, ...state.hands.map(key)].join('|');
    if (!cache.has(id)) { const r = solveTail(state, 0); cache.set(id, r.status === 'exact' ? [r.outcome, r.pointMargin] : r.reason === 'special-priority' ? specialEnd(state) : null); }
    return cache.get(id);
  };
}

// 0.7.5: the fast tail refuses a hand with a quintet (a draw at stock 2 may complete one, also in the card counter's guesses), and the
// whole stock-2 search used to give up: 10 of 86 stock-2 positions in the journals 04–14.12, 3 of the 4 stock-2 leads of the lost match
// 675636020 (14.12). Such an end is finished here by Harbor rules: the holder lays the quintet at once, as the simulator schedules it
// for the play-outs (also out of turn); the answerer gives or beats, whichever is better for him. [outcome, margin] for player 0; null when
// piloth hold one (unresolved rule).
// shortcut: the holder never plays it as plain leads; a full search of that took 3–10 s per position, too slow for the stock-2 deadline.
function specialEnd(start) {
  const holders = start.hands.map(hand => classifyHand(hand, start.trump) === 'quintet');
  if (holders[0] === holders[1]) return null;
  const p = holders[0] ? 0 : 1, value = s => [s.result.winner === null ? 0 : s.result.winner === 0 ? 1 : -1, s.scores[0] - s.scores[1]];
  const laid = S.step({...start, site: 'harbor', value: start.value ?? createRoundValue(), events: [], result: null},
    {type: 'quintet', player: p, cards: start.hands[p].slice()});
  let best = null;
  for (const answer of S.legalActions(laid, 1 - p).filter(a => a.cards)) {
    const end = S.step({...laid, events: []}, answer);
    if (end.phase !== 'finished') return null;
    const v = value(end);
    if (!best || (p === 1 ? v[0] > best[0] || v[0] === best[0] && v[1] > best[1] : v[0] < best[0] || v[0] === best[0] && v[1] < best[1])) best = v;
  }
  return best;
}

// The worlds of the stock-2 search: each unknown card as the first draw fixes the opponent's hand (arena-last-draw.cjs).
function lastDrawWorlds(o) {
  const tableCards = o.table?.cards ?? [];
  const known = [o.openTrump, ...o.hand, ...o.played, ...tableCards], unknown = S.deck.filter(card => !known.includes(card));
  if (new Set(known).size !== known.length || known.some(card => !S.deck.includes(card)) || unknown.length !== o.opponentCount + 1) return null;
  const worlds = [];
  for (const firstDraw of unknown) {
    const opponent = unknown.filter(card => card !== firstDraw), special = classifyHand([...opponent, ...tableCards], o.trump);
    if (special === 'trio') continue;
    if (special === 'quintet') return null;
    worlds.push({weight: evidenceWeight(o, opponent), firstDraw, world: {seed: 0, site: 'arena', leader: o.phase === 'lead' ? 0 : 1, phase: o.phase,
      hands: [o.hand, opponent], stock: [firstDraw, o.openTrump], trump: o.trump, openTrump: o.openTrump, taken: o.playedByPlayer, scores: o.scores,
      table: o.table ? {player: 1, cards: tableCards} : null, value: createRoundValue(), events: [], result: null}});
  }
  return worlds.length ? worlds : null;
}

const same = (a, b) => a.cards.length === b.cards.length && a.cards.every(card => b.cards.includes(card));

// (1) Our lead at stock 2.
function lastDrawLead(o, legal, base, policy, deadline) {
  const leads = legal.filter(move => move.type === 'lead');
  const current = leads.findIndex(move => same(move, base));
  const worlds = lastDrawWorlds(o);
  if (current < 0 || leads.length < 2 || !worlds) return {status: 'unavailable'};
  const end = makeEnd(), totals = leads.map(() => ({real: 0, counting: 0, margin: 0, trioLoss: 0, weight: 0}));
  let gives = 0, answers = 0;
  for (const {world, weight, firstDraw} of worlds) for (const [i, lead] of leads.entries()) {
    if (Date.now() > deadline) return {status: 'budget'};
    const led = playoutStep(world, {...lead, player: 0}), options = harborAnswers(led), after = options.map(a => answerStep(led, a.cards, a.give));
    const trio = after.find(state => state.result?.reason === 'trio' && state.result.winner === 1);
    if (trio) totals[i].trioLoss += weight;
    const real = end(trio ?? answerStep(led, policy(led, 1).cards, false));
    if (!real) return {status: 'unsolved'};
    // The card counter: knows his hand, the played cards and the open trump; if he takes the trick his own draw is any unseen card.
    const unseen = [...led.hands[0], firstDraw];
    let best = null;
    for (const [j, a] of options.entries()) {
      const actual = end(after[j]);
      const guesses = after[j].leader === 0 ? [actual] : unseen.map(card => end(answerStep({...led, hands: [unseen.filter(c => c !== card), led.hands[1]],
        stock: [card, o.openTrump]}, a.cards, a.give)));
      if (!actual || guesses.includes(null)) return {status: 'unsolved'};
      const v = [0, 1].map(k => guesses.reduce((s, g) => s + g[k], 0) / guesses.length);
      if (!best || v[0] < best.v[0] - 1e-9 || v[0] < best.v[0] + 1e-9 && v[1] < best.v[1]) best = {v, actual, give: a.give};
    }
    answers++; gives += best.give;
    Object.assign(totals[i], {real: totals[i].real + weight * real[0], counting: totals[i].counting + weight * best.actual[0],
      margin: totals[i].margin + weight * real[1], weight: totals[i].weight + weight});
  }
  const value = totals.map(t => t.real + t.counting);
  let best = current;
  for (let i = 0; i < leads.length; i++) {
    const a = totals[i], b = totals[best];
    if (value[i] > value[best] + 1e-9 || value[i] > value[best] - 1e-9 && (a.trioLoss < b.trioLoss || a.trioLoss === b.trioLoss && a.margin > b.margin + 1e-9)) best = i;
  }
  const chance = i => (1 + value[i] / (2 * totals[i].weight)) / 2;
  return {status: 'evaluated', move: leads[best], changed: best !== current, worlds: worlds.length, counterGives: answers ? gives / answers : 0,
    chance: chance(best), current: chance(current), moves: leads.map((lead, i) => ({cards: lead.cards, give: false, chance: round3(chance(i))}))};
}

// (2) Our answer at stock 2.
function lastDrawAnswer(o, legal, base, deadline) {
  const worlds = lastDrawWorlds(o);
  const plays = legal.filter(move => move.type === 'play');
  if (!worlds || plays.length < 1) return {status: 'unavailable'};
  const probe = {table: o.table, trump: o.trump};
  const options = plays.flatMap(move => beats(probe, move.cards) ? [{cards: move.cards, give: false}, {cards: move.cards, give: true}] : [{cards: move.cards, give: false}]);
  const current = options.findIndex(a => !a.give && same(a, base));
  if (current < 0 || options.length < 2) return {status: 'unavailable'};
  const end = makeEnd(), totals = options.map(() => [0, 0]);
  let weights = 0;
  for (const {world, weight} of worlds) {
    weights += weight;
    for (const [i, a] of options.entries()) {
      if (Date.now() > deadline) return {status: 'budget'};
      const r = end(answerStep(world, a.cards, a.give));
      if (!r) return {status: 'unsolved'};
      totals[i][0] += weight * r[0]; totals[i][1] += weight * r[1];
    }
  }
  let best = current;
  for (let i = 0; i < options.length; i++)
    if (totals[i][0] > totals[best][0] + 1e-9 || totals[i][0] > totals[best][0] - 1e-9 && totals[i][1] > totals[best][1] + 1e-9) best = i;
  const chance = i => (1 + totals[i][0] / weights) / 2;
  return {status: 'evaluated', move: options[best].give ? {type: 'give', cards: options[best].cards} : plays.find(move => same(move, options[best])),
    changed: best !== current, give: options[best].give, worlds: worlds.length, chance: chance(best), current: chance(current),
    moves: options.map((a, i) => ({cards: a.cards, give: a.give, chance: round3(chance(i))}))};
}

// One deal to its end with the network for piloth sides (arena rules) and the Harbor end at empty stock.
function playout(start, policy) {
  let s = start;
  const end = makeEnd();
  for (let turn = 0; turn < 120; turn++) {
    if (s.phase === 'finished') return {win: s.result.winner === null ? .5 : Number(s.result.winner === 0), margin: s.scores[0] - s.scores[1]};
    if (s.phase === 'unresolved') return null;
    if (!s.stock.length && s.phase === 'lead') { const r = end(s); if (r) return {win: (1 + r[0]) / 2, margin: r[1]}; }
    if (s.hands.some(hand => classifyHand(hand, s.trump) === 'quintet')) { s = S.advance({...s, events: []}, ['simple', 'simple'], S.random(17)); continue; }
    const player = s.table ? 1 - s.table.player : s.leader;
    s = playoutStep(s, {...policy(s, player), player});
  }
  return null;
}

// (3) Our answer at stock 4 or more, when a set beats his lead.
function giveCheck(o, legal, base, policy, {maxMs = 1500, minWorlds = 32, maxWorlds = 256, until = Infinity} = {}) {
  const view = {...o, site: 'arena', value: {agreed: 1, lastProposer: null, pending: null}};
  const probe = {table: o.table, trump: o.trump};
  const givable = legal.filter(move => move.type === 'play' && beats(probe, move.cards));
  if (!givable.length) return {status: 'unavailable'};
  const candidates = [{...base, give: false}, ...givable.map(move => ({cards: move.cards, give: true}))];
  const rng = S.random(observationSeed(view) ^ 0xc915), started = Date.now(), evidence = [], points = candidates.map(() => 0);
  let failed = 0;
  while (evidence.length < maxWorlds && (evidence.length < minWorlds || Date.now() - started < maxMs) && failed < 64 && Date.now() < until) {
    const world = sampleWorld(view, rng);
    const results = candidates.map(c => playout(c.give ? answerStep(world, c.cards, true) : playoutStep(world, {...base, player: 0}), policy));
    if (results.includes(null)) { failed++; continue; }
    evidence.push(results.map(r => r.win));
    results.forEach((r, i) => { points[i] += r.margin; });
    if (Date.now() - started > 4 * maxMs) break;
  }
  if (evidence.length < minWorlds) return {status: 'budget', worlds: evidence.length};
  const means = candidates.map((_, i) => evidence.reduce((s, e) => s + e[i], 0) / evidence.length);
  const pick = choosePlayoutMove({evidence, worlds: evidence.length, means, pointMeans: points.map(p => p / evidence.length)}, 0, {minGain: .01, z: 1});
  const chosen = candidates[pick.index];
  return {status: 'evaluated', move: chosen.give ? {type: 'give', cards: chosen.cards} : base, changed: pick.changed, give: chosen.give, worlds: evidence.length,
    candidates: candidates.length, gain: pick.gain, se: pick.se, means: means.map(m => Math.round(m * 1000) / 1000), elapsedMs: Date.now() - started,
    moves: candidates.map((c, i) => ({cards: c.cards, give: c.give, chance: round3(means[i])}))};
}
// 0.7.7: every evaluated move with its chance goes into the trace (harbor-advice-cost.cjs shows the price of the player's own move).
function round3(x) { return Math.round(x * 1000) / 1000; }

// pilot: {choose (the pilot's chooseAction), playoutPolicy}. Same arguments as chooseAction.
function chooseHarbor(pilot, model, observation, legal, trace, options = {}) {
  const base = pilot.choose(model, observation, legal, trace, {...options, give: true});
  const o = observation;
  if (options.rolloutReviews === false || !base || base.type === 'quintet' || !o.openTrump || !(o.stockCount >= 2) || o.table?.quintet ||
      !o.playedByPlayer || !o.played || legal.some(move => move.type === 'quintet')) return base;
  const which = o.phase === 'lead' ? o.stockCount === 2 ? 'lead' : null : o.stockCount === 2 ? 'answer' : 'give';
  if (!which || which === 'give' && trace?.giveCandidates && trace.answerPlayouts?.status === 'estimated') return base;
  const started = Date.now();
  let found;
  try {
    const policy = pilot.playoutPolicy(model);
    const until = options.deadline ?? Infinity;
    found = which === 'lead' ? lastDrawLead(o, legal, base, policy, Math.min(started + 4000, until))
      : which === 'answer' ? lastDrawAnswer(o, legal, base, Math.min(started + 4000, until)) : giveCheck(o, legal, base, policy, {until});
  } catch (error) {
    found = {status: 'error', error: String(error?.message || error).slice(0, 120)};
  }
  const {move, ...rest} = found;
  if (trace) trace.harbor = {which, ...rest, ms: Date.now() - started};
  if (found.status !== 'evaluated' || !found.changed) return base;
  if (trace) trace.method = {lead: 'harbor-last-draw-lead', answer: 'harbor-last-draw-answer', give: 'harbor-give-answer'}[which];
  return move;
}

module.exports = {chooseHarbor, answerStep, harborAnswers, lastDrawLead, lastDrawAnswer, giveCheck, playout, specialEnd};
