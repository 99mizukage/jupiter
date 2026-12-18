'use strict';
// 0.2.51: play-out evaluation of candidate moves — the method of the 21.11 decision audit (oracle B), fast enough for a turn.
// For every sampled world (hidden cards consistent with the observation) each candidate is played, piloth sides continue
// with the given policy (the no-review controller with the shipped model) until the stock is empty, and the rest of the
// deal is solved exactly (arena-endgame-fast). All candidates share the same worlds, so their differences are paired.
// The former checks (planMidgame) played out with simple players, a random opponent in every 4th world and no exact end;
// the audit found the leads they checked as costly as the leads they did not check.
const S = require('../outputs/trio-agent/simulator.cjs');
const {sampleWorld, observationSeed} = require('../outputs/trio-agent/midgame.cjs');
const {classifyHand} = require('../outputs/trio-agent/combinations.cjs');
const {cover} = require('../outputs/trio-agent/quintet.cjs');
const {solveTail} = require('./arena-endgame-fast.cjs');
const {resolveResponse} = require('../outputs/trio-agent/response.cjs');
const {drawAfterTrick} = require('../outputs/trio-agent/draw.cjs');
const V = require('../outputs/trio-agent/round-value.cjs');
const N = require('./neural-policy.cjs');
const {solveTail: harborTail} = require('./harbor-endgame-fast.cjs');

// Step 5 of the owner's plan (16.12.2026): a network learnt by Harbor rules (self-play by those rules, 16.12.2026). When the file
// outputs/arena-qnet/harbor-net.json is present, every play-out moves by Harbor rules while the stock lasts — the answerer may
// beat or give any set, a beating one too — piloth sides by argmax of that network (a beat before a give of the same cards on equal
// scores), and the empty-stock end is solved by Harbor rules. Step 7 (18.12): the opponent rule of step В stays on — in a world's
// letsGo positions the opponent gives (any set, as Harbor allows) by the network's best give. Without the file: 0.7.6/0.7.7.
// Point 5a (19.12.2026): harbor-net-fast.cjs values all options of a move at once (position part of the first layer once, table
// tanh; values within ~1e-11 of N.compile, same choice on the checked moves); N.compile stays where WebAssembly is unavailable.
const {compileFast} = require('./harbor-net-fast.cjs');
let harborNet = null, harborFast = null;
try { const model = require('../outputs/arena-qnet/harbor-net.json'); harborNet = N.compile(model); harborFast = compileFast(model); } catch { harborNet = null; }
const setHarborNet = model => { harborNet = model ? N.compile(model) : null; harborFast = model ? compileFast(model) : null; };
function harborNetMove(state, player, lets = false) {
  let legal = S.legalActions({...state, site: 'harbor'}, player).filter(a => a.cards && a.type !== 'quintet')
    .sort((a, b) => Number(a.type === 'give') - Number(b.type === 'give'));
  if (lets && legal.some(a => a.type === 'give')) legal = legal.filter(a => a.type === 'give');
  const view = playoutView(state, player);
  if (harborFast) { const v = harborFast.values(view, legal); let b = 0; for (let i = 1; i < v.length; i++) if (v[i] > v[b]) b = i; return legal[b]; }
  let best = legal[0], top = -Infinity;
  for (const a of legal) { const v = harborNet.predict(N.fastFeatures(view, {...a, player: 0})); if (v > top) { top = v; best = a; } }
  return best;
}

// 0.2.64: S.step for play-outs. Every play-out action comes from the legal list, so the legality scan and the invariant
// check of S.step are skipped, and the state is copied structurally instead of through JSON. The transitions are those of
// S.step for lead / quintet / play (end(), special() copied from simulator.cjs); arena-playout-step-0.2.64.test.cjs
// compares the next state with S.step on random play-outs. Events are not recorded (play-outs never read them).
function finishDeal(s, winner, reason) {
  s.phase = 'finished';
  s.result = {winner, reason, matchPoints: winner === null ? 0 : s.value.agreed};
  if (winner !== null) s.value = V.finishRound(s.value, winner, reason === 'trio' ? 'trio' : 'normal-win');
}
function playoutStep(state, action) {
  const s = {...state, hands: [state.hands[0].slice(), state.hands[1].slice()], stock: state.stock.slice(),
    taken: [state.taken[0].slice(), state.taken[1].slice()], scores: state.scores.slice(),
    table: state.table ? {...state.table, cards: state.table.cards.slice()} : null, events: [], lastDecision: null};
  const player = action.player;
  if (action.type === 'lead' || action.type === 'quintet') {
    if (action.type === 'quintet' && s.table) s.hands[s.table.player].push(...s.table.cards);
    s.hands[player] = s.hands[player].filter(card => !action.cards.includes(card));
    s.table = {player, cards: action.cards.slice(), quintet: action.type === 'quintet'};
    s.phase = 'response';
    return s;
  }
  if (!['play', 'beat', 'give'].includes(action.type)) throw Error('playout-step: ' + action.type);
  // step 5: 'beat' and 'give' are Harbor answers (a given beating set goes to the leader)
  const result = resolveResponse({lead: s.table.cards, response: action.cards, trump: s.trump, site: action.type === 'play' ? s.site : 'harbor', action: action.type});
  const winner = result.winner === 'leader' ? s.table.player : player;
  s.hands[player] = s.hands[player].filter(card => !action.cards.includes(card));
  s.taken[winner].push(...result.captured);
  s.scores[winner] += result.points;
  s.table = null;
  s.leader = winner;
  const drawn = drawAfterTrick({hands: s.hands, stock: s.stock, winner});
  s.hands = drawn.hands;
  s.stock = drawn.stock;
  s.phase = 'lead';
  const trio = s.hands.map(hand => classifyHand(hand, s.trump) === 'trio');
  if (trio[0] && trio[1]) { s.phase = 'unresolved'; s.issue = 'simultaneous-trio'; }
  else if (trio[0] || trio[1]) finishDeal(s, trio[0] ? 0 : 1, 'trio');
  if (s.phase === 'lead' && s.hands[0].length === 0 && s.hands[1].length === 0)
    finishDeal(s, s.scores[0] === s.scores[1] ? null : s.scores[0] > s.scores[1] ? 0 : 1, s.scores[0] === s.scores[1] ? 'draw' : 'normal-win');
  return s;
}

// The seat-relative view the controller works with (as work/arena-learner-data.cjs view()).
function playoutView(state, player) {
  const o = S.observation(state, player);
  return {...o, player: 0, leader: Number(state.leader !== player), scores: [state.scores[player], state.scores[1 - player]],
    playedByPlayer: [state.taken[player], state.taken[1 - player]], table: state.table ? {...state.table, player: 1} : null};
}

// 0.2.68: a person who is behind keeps his trumps for a Trio; the network never does, so the play-outs called such deals won
// (match m13: 100 %, lost to a Trio and with it the match). On 474 older deals with people the results fit a share of
// 0.38 of trump keepers (95 % 0.20-0.48; Trio-Calc-0.2.68-2026-12-07/trio-q.cjs), so every third world gets one.
function trioThreat(observation) {
  const {hand, played, table, trump, scores, stockCount, player: me} = observation;
  if (!played || stockCount > 8 || scores[me] < 30 || scores[me] <= scores[1 - me]) return false;
  const seen = [...hand, ...played, ...(table?.cards ?? [])];
  return S.deck.filter(card => card.endsWith(trump) && !seen.includes(card)).length >= 5;
}
// Step В (15.12.2026, owner: «Да, готовь»). Harbor journal 04–14.12 (the cover check of 14.12): on our single
// non-trump lead of 6..K the opponent took the trick 46 % of the time (267 leads), while the network of these play-outs would take 88 %:
// he lets 48 % of such tricks go and keeps his cards (10s, aces and trump leads he takes as the network does). So in every world, while
// the stock lasts, the opponent answering such a lead plays without beating in 48 % of cases: the network's move among the answers that
// do not beat (all answers when none is left). The 48 % draw is a hash of the world's index and the position, so the candidates of one
// world meet the same choice in the same position.
const LET_P = 0.48, CHEAP = new Set(['6', '7', '8', '9', 'J', 'Q', 'K']);
function letsGo(state, salt) {
  const lead = state.table?.cards;
  if (!lead || lead.length !== 1 || !state.stock.length || lead[0].endsWith(state.trump) || !CHEAP.has(lead[0].slice(0, -1))) return false;
  const key = [salt, lead[0], ...state.hands[1 - state.table.player].slice().sort(), state.stock.length].join('|');
  let h = 2166136261;
  for (let i = 0; i < key.length; i++) h = Math.imul(h ^ key.charCodeAt(i), 16777619) >>> 0;
  return h / 4294967296 < LET_P;
}
const beatsLead = (state, action) => cover(state.table.cards, action.cards, state.trump) !== null;
const thinkWorld = (observation, rng, index) => {
  const world = sampleWorld(observation, rng), opponent = 1 - observation.player;
  const keeper = index % 3 === 2 && trioThreat(observation) ? {keeper: opponent} : {};
  return {...world, ...keeper, letter: opponent, letSalt: index};
};
// The keeper's move: as few trumps as possible; he gives the fewest points and leads the most cards. null: he plays like the network.
function keepTrumps(state, player) {
  const trumps = cards => cards.filter(card => card.endsWith(state.trump)).length;
  if (!state.stock.length || trumps(state.hands[player]) < 2) return null;
  const legal = S.legalActions(state, player).filter(action => action.cards && action.type !== 'quintet');
  const least = Math.min(...legal.map(action => trumps(action.cards)));
  return legal.filter(action => trumps(action.cards) === least)
    .sort((a, b) => state.table ? S.sum(a.cards) - S.sum(b.cards) : b.cards.length - a.cards.length)[0] ?? null;
}

// One deal to its end from `start`; returns the deal result for seat `me`, or null when the simulator cannot resolve it.
function playout(start, me, policy) {
  let s = start;
  for (let turn = 0; turn < 120; turn++) {
    if (s.phase === 'finished') return {win: s.result.winner === null ? .5 : Number(s.result.winner === me), margin: s.scores[me] - s.scores[1 - me]};
    if (s.phase === 'unresolved') return null;
    if (s.stock.length === 0) {
      const end = (harborNet ? harborTail : solveTail)(s, me);
      if (end.status === 'exact') return {win: (1 + end.outcome) / 2, margin: end.pointMargin};
    }
    // A five-card one-suit hand: the simulator schedules it, as in the audit's continuation (arena-controller-values).
    if (s.hands.some(hand => classifyHand(hand, s.trump) === 'quintet')) { s = S.advance({...s, events: []}, ['simple', 'simple'], S.random(17)); continue; }
    const player = s.table ? 1 - s.table.player : s.leader;
    const keep = s.keeper === player && keepTrumps(s, player);
    const lets = s.letter === player && letsGo(s, s.letSalt);
    if (harborNet) { s = playoutStep(s, {...(keep || harborNetMove(s, player, lets)), player}); continue; }
    s = playoutStep(s, {...(keep || policy(s, player, lets && (action => !beatsLead(s, action)))), player});
  }
  throw Error('playout-turn-limit');
}

// Candidates are the actor's legal moves (player 0 of the observation). Worlds are added until maxWorlds or the time budget;
// a world counts only when every candidate finished on it.
function evaluateCandidates(observation, candidates, policy, {maxMs = 2000, minWorlds = 32, maxWorlds = 256, seedSalt = 0x251, clock = Date.now, stop = null} = {}) {
  const started = clock(), me = observation.player;
  const report = (status, more = {}) => ({status, ...more, elapsedMs: clock() - started});
  if (candidates.length < 2) return report('unavailable', {reason: 'single-candidate'});
  const rng = S.random(observationSeed(observation) ^ seedSalt);
  const evidence = [], marginSums = candidates.map(() => 0);
  let rejected = 0, reason = null;
  try {
    while (evidence.length < maxWorlds) {
      if (clock() - started >= maxMs) { reason = 'budget'; break; }
      const world = thinkWorld(observation, rng, evidence.length + rejected), values = [], margins = [];
      let complete = true;
      for (const candidate of candidates) {
        if (clock() - started >= maxMs) { complete = false; reason = 'budget'; break; }
        const result = playout(playoutStep(world, {...candidate, player: me}), me, policy);
        if (!result) { complete = false; break; }
        values.push(result.win); margins.push(result.margin);
      }
      if (!complete) {
        if (reason === 'budget') break;
        if (++rejected > maxWorlds) { reason = 'unresolved-worlds'; break; }
        continue;
      }
      evidence.push(values);
      margins.forEach((m, i) => { marginSums[i] += m; });
      // 0.2.64 (T15): adaptive stop, checked every 64 worlds from minWorlds on.
      if (stop && evidence.length >= minWorlds && evidence.length % 64 === 0 && stop(evidence)) { reason = 'adaptive-stop'; break; }
    }
  } catch (e) {
    return report('unavailable', {reason: e.message, worlds: evidence.length});
  }
  const worlds = evidence.length;
  if (worlds < minWorlds) return report('limited', {reason: reason || 'insufficient-worlds', worlds, rejected});
  return report('estimated', {worlds, rejected, adaptiveStop: reason === 'adaptive-stop', evidence, means: candidates.map((_, i) => evidence.reduce((s, e) => s + e[i], 0) / worlds),
    pointMeans: marginSums.map(m => m / worlds)});
}

// Many candidates (a lead has up to ~16): screen all of them on a few worlds, keep the current move and the best
// keep-1 others, and decide only on fresh worlds, so the screening's lucky draws do not inflate the gain.
function screenAndConfirm(observation, candidates, currentIndex, policy, {maxMs = 2400, screenWorlds = 24, screenShare = .45, keep = 4,
  minWorlds = 32, maxWorlds = 256, seedSalt = 0x251, clock = Date.now, stop = null} = {}) {
  const started = clock(), left = () => maxMs - (clock() - started);
  if (candidates.length <= keep) {
    const all = evaluateCandidates(observation, candidates, policy, {maxMs, minWorlds, maxWorlds, seedSalt, clock,
      stop: stop && (evidence => stop(evidence, currentIndex))});
    return {...all, kept: candidates.map((_, i) => i), screen: null};
  }
  const screen = evaluateCandidates(observation, candidates, policy, {maxMs: Math.min(left(), screenShare * maxMs),
    minWorlds: Math.min(12, screenWorlds), maxWorlds: screenWorlds, seedSalt, clock});
  if (screen.status !== 'estimated') return {...screen, kept: null, screen: null};
  const others = candidates.map((_, i) => i).filter(i => i !== currentIndex)
    .sort((a, b) => screen.means[b] - screen.means[a] || screen.pointMeans[b] - screen.pointMeans[a]);
  const kept = [currentIndex, ...others.slice(0, keep - 1)].sort((a, b) => a - b);
  const confirm = evaluateCandidates(observation, kept.map(i => candidates[i]), policy, {maxMs: Math.max(0, left()), minWorlds, maxWorlds,
    seedSalt: seedSalt ^ 0x5a5a, clock, stop: stop && (evidence => stop(evidence, kept.indexOf(currentIndex)))});
  return {...confirm, elapsedMs: clock() - started, kept, screen: {worlds: screen.worlds, means: screen.means, elapsedMs: screen.elapsedMs}};
}

// Keep the current move unless another one wins more deals on the same worlds by at least 3 percentage points, by two
// worlds and by 1.64 standard errors of the paired difference (the rule of the existing response reviews).
function choosePlayoutMove(result, currentIndex, {minGain = .03, z = 1.64} = {}) {
  const {means, pointMeans, evidence, worlds} = result;
  let best = currentIndex;
  means.forEach((m, i) => {
    if (m > means[best] || (m === means[best] && best !== currentIndex && pointMeans[i] > pointMeans[best])) best = i;
  });
  if (best === currentIndex) return {index: currentIndex, best, gain: 0, se: 0, changed: false};
  const d = evidence.map(e => e[best] - e[currentIndex]);
  const gain = d.reduce((s, x) => s + x, 0) / worlds;
  const se = Math.sqrt(d.reduce((s, x) => s + (x - gain) ** 2, 0) / (worlds * (worlds - 1)));
  const changed = gain >= Math.max(minGain, 2 / worlds, z * se);
  return {index: changed ? best : currentIndex, best, gain, se, changed};
}

// 0.2.64 (T15): stop adding worlds when the choosePlayoutMove decision with {minGain, z} can no longer change:
// (a) no other move can reach the switching threshold (gain + z SE < minGain for each), or (b) the best other move has
// passed it and leads every other move by z SE of the paired difference.
function adaptiveStop(evidence, current, {minGain = .01, z = 2} = {}) {
  const n = evidence.length;
  if (n < 2 || !(current >= 0)) return false;
  const stat = (a, b) => {
    let s = 0, q = 0;
    for (const e of evidence) { const d = e[a] - e[b]; s += d; q += d * d; }
    const m = s / n;
    return {m, se: Math.sqrt(Math.max(0, q / n - m * m) / (n - 1))};
  };
  const others = evidence[0].map((_, i) => i).filter(i => i !== current).map(i => ({i, ...stat(i, current)}));
  if (!others.length) return true;
  if (others.every(o => o.m + z * o.se < minGain)) return true;
  const best = others.reduce((a, b) => b.m > a.m ? b : a);
  if (best.m < Math.max(minGain, 2 / n, z * best.se)) return false;
  return others.every(o => { if (o.i === best.i) return true; const d = stat(best.i, o.i); return d.m > 0 && d.m >= z * d.se; });
}

module.exports = {setHarborNet, harborNetMove, letsGo, playoutView, playout, playoutStep, thinkWorld, trioThreat, keepTrumps, evaluateCandidates, screenAndConfirm, choosePlayoutMove, adaptiveStop};
