'use strict';

const {solveEndgame} = require('../outputs/trio-agent/endgame.cjs');
const {validateRoundValue: validate} = require('../outputs/trio-agent/round-value.cjs');
const {deck, sum, legalActions} = require('../outputs/trio-agent/simulator.cjs');
const {cover} = require('../outputs/trio-agent/quintet.cjs');
const {classifyHand} = require('../outputs/trio-agent/combinations.cjs');

function knownOpponentTrio({hand, played, table, trump, stockCount, opponentCount, player = 0}) {
  if (stockCount !== 0 || !/^[SHDC]$/.test(trump) || !Array.isArray(hand) || !Array.isArray(played)) return null;
  const onTable = table?.cards ?? [];
  const opposingTable = table?.player === 1 - player ? onTable : [];
  if (opponentCount + opposingTable.length !== 5) return null;
  const visible = [...hand, ...played, ...onTable];
  const known = new Set(visible);
  if (known.size !== visible.length || visible.some(card => !deck.includes(card)) || known.size + opponentCount !== deck.length) return null;
  const opposingHand = [...deck.filter(card => !known.has(card)), ...opposingTable];
  return opposingHand.every(card => card.endsWith(trump)) ? opposingHand : null;
}

// 0.2.61 (29.11.2026, Trio-Secured61-2026-11-29): 61 card points do not win the deal while the opponent may hold or still
// collect a Trio — on the site a laid-out Trio wins whatever the points. In the journals our 61+ with five or more unseen
// trumps (not in our hand, not taken, not on the table, not the open trump) lost 12 of 26 known deals (1 of 847 with fewer),
// and every deal where the opponent then answered our secured-61 raise with a raise of his own was lost (5 of 5 known, 24
// match points). Returns the unseen trumps when a Trio is possible, otherwise null.
function opponentTrioPossible({hand, played, table, trump, openTrump, stockCount, opponentCount}) {
  if (!/^[SHDC]$/.test(trump) || !Array.isArray(hand) || !Array.isArray(played) || !Number.isInteger(stockCount) ||
      !Number.isInteger(opponentCount)) return null;
  if (stockCount === 0 && opponentCount < 5) return null; // no draws left: a Trio needs five cards in his hand
  const seen = new Set([...hand, ...played, ...(table?.cards ?? []), ...(openTrump ? [openTrump] : [])]);
  const unseen = deck.filter(card => card.endsWith(trump) && !seen.has(card));
  return unseen.length >= 5 ? unseen : null;
}

function trioOfferDecision(cards, pending, agreed, available, trace) {
  if (trace) { trace.method = 'opponent-trio'; trace.opponentTrio = cards; }
  return {action: pending && available.includes('refuse') ? 'refuse' : null,
    ...(pending ? {points: agreed} : {}), outcome: -1, reason: 'opponent-trio'};
}

// 0.2.48: our own Trio — five trumps in hand. The pilot lays all five out on its next move, in reply to the opponent's
// lead too, and the site counts an automatic win whatever the card points (owner, 21.11.2026). The deal is therefore
// won: raise first on our turn, and answer the opponent's raise with a counter-raise where offered, otherwise accept.
function ownTrio(hand, trump) {
  try { return Array.isArray(hand) && hand.length === 5 && classifyHand(hand, trump) === 'trio'; } catch { return false; }
}

function ownTrioOfferDecision(offered, available, trace) {
  if (trace) trace.method = 'own-trio';
  const counter = offered < 6 && available.includes('counter');
  return {action: counter ? 'counter' : available.includes('accept') ? 'accept' : null,
    points: counter ? offered + 1 : offered, outcome: 1, reason: 'own-trio'};
}

function guaranteedTrick(observation, legal, trace) {
  const {player, scores, hand, played, table, trump, stockCount, openTrump} = observation;
  if (observation.site !== 'arena' || !Array.isArray(played) || !Array.isArray(hand) ||
      !Number.isInteger(scores?.[player]) || scores[player] >= 61) return null;
  const visible = [...played, ...hand, ...(table?.cards ?? []), ...(openTrump ? [openTrump] : [])];
  const known = new Set(visible);
  if (known.size !== visible.length || visible.some(card => !deck.includes(card)) ||
      visible.length + observation.opponentCount + stockCount - Number(Boolean(openTrump)) !== deck.length ||
      sum(played) !== scores[0] + scores[1]) return null;
  const unknown = deck.filter(card => !known.has(card));
  const response = observation.phase === 'response';
  // 0.2.55 (owner, 23.11.2026): the two hard guards — "an opponent might still draw a Trio" (stock > 0 and fewer than five
  // trumps seen) and "the opponent might answer our lead with a quintet" (five unseen cards of a suit) — blocked the
  // proof even when that chance was a fraction of a percent, so the pilot raised only after taking the 61-point trick, and
  // people, seeing the points gone, accepted 37–44 % of those raises against 56–70 % before the trick. Now piloth chances
  // are bounded from above and the proof stands while their sum is at most GUARANTEE_RISK_LIMIT.
  const risk = guaranteeRisk(observation, unknown);
  if (risk.total > GUARANTEE_RISK_LIMIT) return null;
  const cheapest = response ? [] : unknown.slice().sort((a, b) => sum([a]) - sum([b]));
  for (const action of legal) {
    if (!action.cards?.length) continue;
    const count = action.cards.length;
    if (response) {
      // The lead is already fixed. A mixed response can cover it in full.
      if (!table || table.quintet || action.type !== 'play' || count !== table.cards.length ||
          cover(table.cards, action.cards, trump) === null) continue;
    } else if (action.type !== 'lead' || !unbeatableLead(action.cards, unknown, trump)) continue;
    const minimum = response ? sum(table.cards) : sum(cheapest.slice(0, count));
    const minimumScore = scores[player] + sum(action.cards) + minimum;
    if (minimumScore >= 61) {
      if (trace) trace.guarantee = {action, minimumScore, minimumOpponentCardPoints: minimum,
        risk: {trio: +risk.trio.toFixed(4), quintet: +risk.quintet.toFixed(4)}};
      return action;
    }
  }
  return null;
}

// 0.2.55: a lead nobody can beat — no set of still unseen cards covers it (trumps over plain cards included), so whatever
// the opponent holds, the trick is ours. Up to 0.2.54 only all-trump leads were checked (against the strongest unseen trumps).
function unbeatableLead(cards, unknown, trump) {
  const beats = (a, b) => (a.slice(-1) === b.slice(-1) && deck.indexOf(a) > deck.indexOf(b)) || (a.endsWith(trump) && !b.endsWith(trump));
  const useful = unknown.filter(card => cards.some(led => beats(card, led)));
  return useful.length < cards.length || cover(cards, useful, trump) === null;
}

// 0.2.55: upper bounds, from the unseen cards only (every unseen card equally likely to be anywhere):
// - trio: with cards left in the stock, the opponent completes five trumps. Pessimistically he draws the open trump and
//   may keep every trump he ever holds — his current hand and half of the stock — so the bound is the chance that at least
//   four of those unseen cards are trumps (five without the open trump). No stock, no draws: 0.
// - quintet: on our lead with his five cards, those five are one suit — a quintet he answers with, or five trumps, a Trio
//   he lays out over our lead (on the site a Trio is a move, so it can sit in his hand until his turn).
const GUARANTEE_RISK_LIMIT = 0.10;
function choose(n, k) { if (k < 0 || k > n) return 0; let r = 1; for (let i = 1; i <= k; i++) r = r * (n - k + i) / i; return r; }
function atLeast(total, good, drawn, need) {
  let p = 0;
  for (let k = need; k <= Math.min(good, drawn); k++) p += choose(good, k) * choose(total - good, drawn - k) / choose(total, drawn);
  return p;
}
function guaranteeRisk(observation, unknown) {
  const {trump, stockCount, opponentCount, openTrump} = observation;
  let trio = 0;
  if (stockCount > 0) {
    const pool = unknown.length, trumps = unknown.filter(card => card.endsWith(trump)).length;
    const drawn = Math.min(pool, opponentCount + Math.ceil(stockCount / 2) - (openTrump ? 1 : 0));
    trio = atLeast(pool, trumps, Math.max(0, drawn), openTrump ? 4 : 5);
  }
  let quintet = 0;
  if (observation.phase === 'lead' && opponentCount === 5) {
    for (const suit of ['S', 'H', 'D', 'C'])
      quintet += choose(unknown.filter(card => card.endsWith(suit)).length, 5) / choose(unknown.length, 5);
  }
  return {trio, quintet, total: trio + quintet};
}

const offerValues = new Map([['დავი', 2], ['სე', 3], ['ჩარი', 4], ['ფანჯი', 5], ['შაში', 6]]);

// 0.2.54: matchScore is [ours, theirs] for the match to 11; agreed is the current round value (1..5, a raise is possible).
const MATCH_TARGET = 11;
function matchPointRaise(matchScore, agreed) {
  return Array.isArray(matchScore) && matchScore.length === 2 &&
    matchScore.every(points => Number.isInteger(points) && points >= 0 && points < MATCH_TARGET) &&
    Number.isInteger(agreed) && agreed >= 1 && agreed < 6 && matchScore[1] + agreed >= MATCH_TARGET;
}

// 0.2.58 (owner, 28.11.2026): our match score + the value a won deal brings >= 11 — winning this deal already wins the match.
function ownMatchPoint(matchScore, value) {
  return Array.isArray(matchScore) && matchScore.length === 2 &&
    matchScore.every(points => Number.isInteger(points) && points >= 0 && points < MATCH_TARGET) &&
    Number.isInteger(value) && value >= 1 && matchScore[0] + value >= MATCH_TARGET;
}

// 0.2.69 (owner, 08.12.2026): strong opponents refuse a proven raise (at 1,000,000 coins 130 of 179), so the pilot offers x2 earlier:
// from a chance of 0.80 to win the deal, from 0.90 at our 8 or 9 match points. Only the first raise of a deal; everything adviseRaise
// decides itself comes first. Model on 2392 deals: +6.4 pp of matches (Trio-OwnRaise-2026-12-08, RESULT.md and BUILD-0.2.69.md).
// winChance is trace.winChance of chooseAction; without it or without the match score there is no such raise.
function chanceRaise(winChance, matchScore) {
  if (!Number.isFinite(winChance?.chance) || !Array.isArray(matchScore) || matchScore.length !== 2 ||
      !matchScore.every(points => Number.isInteger(points) && points >= 0 && points < MATCH_TARGET - 1)) return null;
  const threshold = matchScore[0] >= 8 ? 0.9 : 0.8;
  if (winChance.chance < threshold) return null;
  return {action: 'raise', points: 2, outcome: null, reason: 'chance-raise', trace: {method: 'chance-raise', ...winChance, threshold}};
}

function offerButtonAction(label, offered) {
  if (label === 'Accept') return 'accept';
  if (label === 'Reject') return 'refuse';
  if (offered < 6 && offerValues.get(label.replace(/\s*↑$/u, '').trim()) === offered + 1) return 'counter';
  return null;
}

function chooseOfferResponse(observation, offered, available, trace, verifiedScores) {
  if (!Number.isInteger(offered) || offered < 2 || offered > 6) {
    return {action: null, reason: 'unknown-round-value'};
  }
  const agreed = offered - 1;
  const opposingTrio = observation && knownOpponentTrio(observation);
  if (opposingTrio) return trioOfferDecision(opposingTrio, true, agreed, available, trace);
  // 0.2.48: before the 61-point rule — our Trio wins even against an opponent who already holds 61 card points.
  if (observation && !observation.table?.quintet && ownTrio(observation.hand, observation.trump)) {
    return ownTrioOfferDecision(offered, available, trace);
  }
  if (verifiedScores?.length === 2 && verifiedScores.every(score => Number.isInteger(score) && score >= 0) &&
      verifiedScores[0] + verifiedScores[1] <= 120 && verifiedScores[1] >= 61) {
    if (trace) trace.method = 'opponent-secured-61';
    return {action: available.includes('refuse') ? 'refuse' : null, points: agreed, outcome: -1,
      reason: 'opponent-secured-61'};
  }
  if (observation) {
    const value = {agreed, lastProposer: agreed === 1 ? null : 0, pending: {player: 1, value: offered}};
    const decision = adviseRaise(observation, value, available, trace);
    if (decision.action || decision.reason !== 'outcome-unproven') return decision;
  }
  if (trace) {
    trace.fallback = 'accept-unproven';
    if (!observation) trace.reason = 'position-not-confirmed';
  }
  // Without a proven loss, keep playing instead of conceding the deal.
  return {action: available.includes('accept') ? 'accept' : null, reason: 'outcome-unproven'};
}

function readOfferValue(text, agreed) {
  // The dialog lists every level. Read the opponent's message, not the legend.
  const matches = [...text.matchAll(/(?:^|\n)[ \t]*მოწინააღმდეგეს\s+სურს\s+(დავი|სე|ჩარი|ფანჯი|შაში)(?=\s|$)/gu)];
  const value = matches.length === 1 ? offerValues.get(matches[0][1]) : null;
  return Number.isInteger(agreed) && agreed >= 1 && value === agreed + 1 ? value : null;
}

function adviseRaise(observation, value, available, trace, {exactMaxMs = 480} = {}) { // 0.2.40 (0.2.39: 240; 0.2.38: 120 ms)
  try { validate(value); } catch { return {action: null, reason: 'unknown-round-value'}; }
  const player = observation.player;
  if (observation.table?.quintet) {
    if (trace) trace.reason = 'quintet-in-progress';
    return {action: null, reason: 'outcome-unproven'};
  }
  if (![0, 1].includes(player) || value.pending?.player === player) return {action: null, reason: 'not-our-offer'};
  if (!value.pending && (!['lead', 'response'].includes(observation.phase) || value.agreed >= 6 || value.lastProposer === player)) {
    return {action: null, reason: 'raise-unavailable'};
  }
  // 0.2.58 (owner, 28.11.2026): when winning this deal at the agreed value already wins the match (our match score + agreed
  // >= 11), a raise cannot gain anything: the opponent does not concede (all 174 recorded raises of this kind in the journals
  // of 13.11–28.11 were accepted), and a lost deal would hand him more points. No raise — also not by the 0.2.54 rule below.
  if (!value.pending && ownMatchPoint(observation.matchScore, value.agreed)) {
    if (trace) { trace.method = 'own-match-point-hold'; trace.matchScore = observation.matchScore.slice(); }
    return {action: null, outcome: null, reason: 'own-match-point'};
  }
  // 0.2.54 (owner, 23.11.2026): when losing this deal at the agreed value already hands the opponent the match (their match
  // score + agreed >= 11), a raise cannot make the loss worse, makes a win worth more, and a refusal gives us the agreed
  // value at once. People raise at once in this position (the raise audit of 22.11 saw it at 9+ points); so does the pilot,
  // without a calculation.
  if (!value.pending && matchPointRaise(observation.matchScore, value.agreed)) {
    if (trace) { trace.method = 'match-point-raise'; trace.matchScore = observation.matchScore.slice(); }
    return {action: available.includes('raise') ? 'raise' : null, points: value.agreed + 1, outcome: null, reason: 'match-point-raise'};
  }
  const opposingTrio = knownOpponentTrio(observation);
  if (opposingTrio) return trioOfferDecision(opposingTrio, Boolean(value.pending), value.agreed, available, trace);
  const score = observation.scores?.[player];
  let outcome;
  if (ownTrio(observation.hand, observation.trump)) {
    outcome = 1; // 0.2.48: see ownTrio — raise before laying out the five trumps
    if (trace) trace.method = 'own-trio';
  } else if (Number.isInteger(score) && score >= 61 && score <= 120) {
    // 0.2.61: see opponentTrioPossible. Once the opponent has raised (now, or earlier in this deal) while a Trio is possible,
    // refuse his raise and raise no more. Our first raise at 61+ stays: 14 of 14 such deals without his raise were won.
    const trioRisk = opponentTrioPossible(observation);
    if (trioRisk && (value.pending?.player === 1 - player || value.lastProposer === 1 - player)) {
      if (trace) { trace.method = 'secured-61-trio-risk'; trace.trioRisk = {unseenTrumps: trioRisk}; }
      return value.pending ? {action: available.includes('refuse') ? 'refuse' : null, points: value.agreed, outcome: null, reason: 'secured-61-trio-risk'}
        : {action: null, outcome: null, reason: 'secured-61-trio-risk'};
    }
    outcome = 1;
    if (trace) trace.method = 'secured-61';
  } else if (observation.stockCount !== 0 || observation.phase === 'response') {
    if (observation.site !== 'arena' || !Array.isArray(observation.hand) ||
        !Number.isInteger(observation.opponentCount) || observation.opponentCount < 0 || observation.opponentCount > 5) {
      return {action: null, reason: 'outcome-unproven'};
    }
    const hands = [null, null];
    hands[player] = observation.hand;
    hands[1 - player] = Array(observation.opponentCount);
    const legal = legalActions({...observation, hands, value: {agreed: 6}}, player)
      .filter(action => ['lead', 'play'].includes(action.type));
    if (guaranteedTrick(observation, legal, trace)) {
      if (trace) trace.method = 'guaranteed-61';
      outcome = 1;
    } else if (observation.stockCount !== 0) {
      if (trace) trace.reason = 'stock-remains-no-guaranteed-trick';
      return {action: null, reason: 'outcome-unproven'};
    }
  }
  if (outcome === undefined) {
    // Evaluate card play at the accepted round value.
    const accepted = value.pending ? {agreed: value.pending.value, lastProposer: value.pending.player, pending: null} : value;
    const result = solveEndgame({...observation, value: accepted}, {maxMs: exactMaxMs});
    if (trace) {
      trace.method = 'endgame';
      trace.endgame = result;
    }
    if (result.status !== 'exact') return {action: null, reason: 'outcome-unproven'};
    outcome = result.outcome;
  }
  const select = (action, points) => ({action: available.includes(action) ? action : null, points, outcome});
  if (!value.pending) return outcome === 1 ? select('raise', value.agreed + 1) : {action: null, outcome};
  if (outcome < 0) return select('refuse', value.agreed);
  // 0.2.58: at our own match point an opponent's raise is accepted, never answered with a counter-raise.
  if (outcome === 1 && value.pending.value < 6 && available.includes('counter') && !ownMatchPoint(observation.matchScore, value.pending.value)) {
    return select('counter', value.pending.value + 1);
  }
  return select('accept', value.pending.value);
}

module.exports = {adviseRaise, chanceRaise, readOfferValue, offerButtonAction, chooseOfferResponse, guaranteedTrick, knownOpponentTrio, trioOfferDecision,
  ownTrio, ownTrioOfferDecision, matchPointRaise, ownMatchPoint, guaranteeRisk, unbeatableLead, GUARANTEE_RISK_LIMIT, opponentTrioPossible};
