'use strict';
// Trio Harbor combo 0.6.4 (04.12.2026): the pilot's exact endgame when some taken cards were never seen (a missed trick, or the
// advisor started in the middle of the deal). 0.6.4 was written for given cards lying face down; on the real table they lie
// open (owner, 07.12.2026), so this is the fallback for unseen cards only. With the
// stock empty the pilot's exact play-out (solveEndgame) then refuses the position — the unseen cards are more than the
// opponent holds — and the move fell to the model with our points short by those cards.
//
// hiddenEndgame() runs the same solveEndgame in every world that fits what was seen: which unseen cards the opponent holds,
// and which went unseen into the piles (their points go to that pile). The move with the best result over the worlds
// is chosen: wins minus losses first, then the average point margin. A move that hands the opponent his 61 loses in every
// world, so it is never chosen while another move can still win or draw.
//
// 0.6.5 (07.12.2026): Harbor rules with the stock empty. A set that beats the lead may be beaten with («побить») or given
// («отдать»), for piloth players; arena always takes with such a set. hiddenEndgame() follows them, exactEndgame() is the
// pilot's exact endgame on a complete picture (raises: harbor-raise.cjs, provenOutcome). The pilot's files stay
// unchanged: with cards left in the stock, or when the solver refuses, the move is the pilot's by arena rules.

const {solveEndgame} = require('../outputs/trio-agent/endgame.cjs');
const {cover} = require('../outputs/trio-agent/quintet.cjs');
const S = require('../outputs/trio-agent/simulator.cjs');
const {chooseAction} = require('./arena-browser.cjs');
const {chooseQuintet} = require('./arena-quintet.cjs');

// The pilot's answer «play» is two moves on Harbor: «beat» when the set beats the whole lead, «give» with any set.
const harborMoves = ({table, trump}, legal) => legal.flatMap(move => move.type !== 'play' ? [move]
  : [...(cover(table.cards, move.cards, trump) !== null ? [{...move, type: 'beat'}] : []), {...move, type: 'give'}]);

// Which button an answer needs; null for a lead and for a five-card combination laid over the opponent's lead.
function answerWord({table, trump, defenderPlaced = []}, {type, cards}) {
  const all = [...cards, ...defenderPlaced];
  if (!table || all.length !== table.cards.length) return null;
  return type === 'give' || cover(table.cards, all, trump) === null ? 'ОТДАТЬ' : 'ПОБИТЬ';
}

// The pilot's own endgame choice (its tie-breaks too) by Harbor rules; null when the solver cannot prove the position.
function exactEndgame(model, view) {
  if (view.observation.stockCount !== 0 || view.fallback || view.combination === 'trio' || view.observation.table?.quintet) return null;
  const started = performance.now();
  const observation = {...view.observation, site: 'harbor'}, legal = harborMoves(observation, view.legal);
  const decision = {legalCount: legal.length, rules: 'harbor'};
  const choose = moves => chooseAction(model, observation, moves, decision);
  const action = view.combination === 'quintet' ? chooseQuintet(observation, legal, decision, choose) : choose(legal);
  if (decision.method !== 'exact-endgame' && decision.quintet?.status !== 'endgame-exact') return null;
  decision.calculationMs = performance.now() - started;
  return {view: {...view, observation, legal}, action, decision, ids: action.cards.map(code => view.hand.find(card => card.code === code).id)};
}

function* combinations(list, k, start = 0, picked = []) {
  if (picked.length === k) { yield picked.slice(); return; }
  for (let i = start; i <= list.length - (k - picked.length); i++) {
    picked.push(list[i]);
    yield* combinations(list, k, i + 1, picked);
    picked.pop();
  }
}

function count(n, k) {
  let result = 1;
  for (let i = 1; i <= k; i++) result = result * (n - k + i) / i;
  return Math.round(result);
}

// A fixed pseudo-random order of the worlds when there are too many to try them all (same position → same advice).
function shuffled(list, seed) {
  const out = list.slice();
  let n = seed >>> 0;
  for (let i = out.length - 1; i > 0; i--) {
    n = (Math.imul(n, 1103515245) + 12345) >>> 0;
    const j = n % (i + 1);
    [out[i], out[j]] = [out[j], out[i]];
  }
  return out;
}

const keyOf = ({type, cards}) => [type, ...cards.slice().sort()].join(' ');

function hiddenEndgame(observation, arenaMoves, {maxMs = 2500, worldMs = 80, maxWorlds = 400} = {}) {
  const missing = observation.degraded?.missingTaken;
  if (observation.stockCount !== 0 || !Array.isArray(missing) || arenaMoves.length < 2) return null;
  const legal = harborMoves(observation, arenaMoves);
  const known = new Set([...observation.hand, ...observation.played, ...(observation.table?.cards ?? [])]);
  const unseen = S.deck.filter(code => !known.has(code));
  if (unseen.length !== observation.opponentCount + missing[0] + missing[1]) return null;
  const started = Date.now();
  const worlds = [];
  const total = count(unseen.length, observation.opponentCount) * count(unseen.length - observation.opponentCount, missing[1]);
  if (total > 20000) return null;
  for (const theirs of combinations(unseen, observation.opponentCount)) {
    const rest = unseen.filter(code => !theirs.includes(code));
    for (const toOpponent of combinations(rest, missing[1])) {
      worlds.push({toUs: rest.filter(code => !toOpponent.includes(code)), toOpponent});
    }
  }
  const order = worlds.length > maxWorlds
    ? shuffled(worlds, unseen.reduce((n, code) => n * 31 + S.deck.indexOf(code), 7)).slice(0, maxWorlds) : worlds;
  const tally = new Map(legal.map(move => [keyOf(move), {move, worlds: 0, wins: 0, draws: 0, losses: 0, margin: 0}]));
  let tried = 0, exact = 0;
  for (const {toUs, toOpponent} of order) {
    if (Date.now() - started > maxMs) break;
    tried++;
    const world = {...observation, site: 'harbor',
      played: [...observation.played, ...toUs, ...toOpponent],
      playedByPlayer: [[...(observation.playedByPlayer?.[0] ?? []), ...toUs], [...(observation.playedByPlayer?.[1] ?? []), ...toOpponent]],
      scores: [observation.scores[0] + S.sum(toUs), observation.scores[1] + S.sum(toOpponent)]};
    delete world.degraded;
    const candidates = [];
    const answer = solveEndgame(world, {maxMs: worldMs, onCandidate: candidate => candidates.push(candidate)});
    if (answer.status !== 'exact') continue;
    exact++;
    for (const {action, outcome, pointMargin} of candidates) {
      const entry = tally.get(keyOf(action));
      if (!entry) continue;
      entry.worlds++;
      if (outcome > 0) entry.wins++; else if (outcome < 0) entry.losses++; else entry.draws++;
      entry.margin += pointMargin;
    }
  }
  const ranked = [...tally.values()].filter(entry => entry.worlds > 0).map(entry => ({...entry,
    score: (entry.wins - entry.losses) / entry.worlds, average: entry.margin / entry.worlds}))
    .sort((a, b) => b.score - a.score || b.average - a.average || S.sum(a.move.cards) - S.sum(b.move.cards));
  if (!ranked.length || exact < Math.min(order.length, 3)) return null;
  return {action: ranked[0].move, trace: {method: 'hidden-endgame', worlds: worlds.length, tried, exact, missing: missing.slice(),
    elapsedMs: Date.now() - started,
    ranked: ranked.slice(0, 4).map(entry => ({type: entry.move.type, cards: entry.move.cards, worlds: entry.worlds, wins: entry.wins, draws: entry.draws,
      losses: entry.losses, average: Math.round(entry.average * 10) / 10}))}};
}

module.exports = {hiddenEndgame, exactEndgame, answerWord};
