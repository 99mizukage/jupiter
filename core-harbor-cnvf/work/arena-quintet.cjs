'use strict';

const S = require('../outputs/trio-agent/simulator.cjs');
const {classifyHand} = require('../outputs/trio-agent/combinations.cjs');
const {cover} = require('../outputs/trio-agent/quintet.cjs');
const {solveEndgame} = require('../outputs/trio-agent/endgame.cjs');
const {planMidgame, observationSeed} = require('../outputs/trio-agent/midgame.cjs');
const {evidenceWeight} = require('../outputs/trio-agent/opponent-belief.cjs');

// 0.2.49 (owner, 21.11.2026): our own quintet — five cards of one plain suit — goes out like Trio: all five cards in one
// move, on our lead or over the opponent's lead. Unlike Trio it is not an automatic win. The opponent answers with five
// cards (his lead goes back into his hand); if he beats every one of ours he takes all ten cards, otherwise we do
// (RULES.json quintet; match m11 deal 13 took 39 points with A♦ 10♦ Q♦ 9♦ 8♦). Before the move the pilot estimates
// the chance that the opponent holds cards that beat all five, and compares the five-card move with its best ordinary
// move by sampled play-outs of the deal (exactly at stock 0). The five-card move is made unless it does worse.
// Until 0.2.48 the five cards went out on our lead without any check and were never offered in reply
// (match m12 deal 1 answered K♦ Q♦ with 9♠ 8♠ holding 10♠ Q♠ J♠ 9♠ 8♠, which the opponent could not beat).

const COVER_SAMPLES = 2000;
const REVIEW_MS = 1500;

// Chance that the opponent can beat all five cards of `five`. Over our lead his answer is his hand; over his own lead it
// is his hand plus the cards he led. Hidden cards are sampled from the unseen ones (exact once the stock is empty),
// weighted by his visible behaviour as in the other searches; hands that would be Trio are left out, as in sampleWorld.
function coverChance(observation, five) {
  const {hand, trump, table, played = [], openTrump, opponentCount, stockCount} = observation;
  if (!Array.isArray(five) || five.length !== 5 || !/^[SHDC]$/.test(trump ?? '')) return null;
  const lead = table?.player === 1 ? table.cards : [];
  const known = [...hand, ...played, ...lead, ...(openTrump ? [openTrump] : [])];
  if (new Set(known).size !== known.length || known.some(card => !S.deck.includes(card))) return null;
  const pool = S.deck.filter(card => !known.includes(card));
  const need = 5 - lead.length;
  if (opponentCount !== need || pool.length < need) return null;
  if (stockCount === 0) {
    if (pool.length !== need) return null;
    return {chance: cover(five, [...pool, ...lead], trump) === null ? 0 : 1, samples: 1, exact: true};
  }
  const rng = S.random(observationSeed(observation) ^ 0x4d414c59);
  let covered = 0, weights = 0, samples = 0;
  for (let n = 0; n < COVER_SAMPLES; n++) {
    const cards = pool.slice();
    for (let i = 0; i < need; i++) { const j = i + Math.floor(rng() * (cards.length - i)); [cards[i], cards[j]] = [cards[j], cards[i]]; }
    const opponent = cards.slice(0, need);
    try { if (classifyHand([...opponent, ...lead], trump) === 'trio') continue; } catch { continue; }
    const weight = observation.opponentEvidence ? evidenceWeight(observation, opponent) : 1;
    if (!(weight > 0)) continue;
    samples++;
    weights += weight;
    if (cover(five, [...opponent, ...lead], trump) !== null) covered += weight;
  }
  return weights > 0 ? {chance: covered / weights, samples, exact: false} : null;
}

// legal: the ordinary moves plus the five-card one (a five-card lead, or {type: 'quintet'} over the opponent's lead).
// chooseOrdinary(actions) is the pilot's usual choice among ordinary moves (model, rules and searches).
function chooseQuintet(observation, legal, trace, chooseOrdinary, {maxMs = REVIEW_MS} = {}) {
  const five = legal.find(action => action.cards?.length === 5 && ['lead', 'quintet'].includes(action.type));
  const ordinary = legal.filter(action => action !== five);
  if (!five) return chooseOrdinary(legal);
  const method = observation.phase === 'lead' ? 'own-quintet' : 'own-quintet-response';
  const review = {coverChance: null, coverSamples: 0, exact: false, status: null, chosen: null};
  if (trace) trace.quintet = review;
  const take = () => { review.chosen = 'five'; if (trace) trace.method = method; return five; };
  const chance = coverChance(observation, five.cards);
  if (chance) Object.assign(review, {coverChance: chance.chance, coverSamples: chance.samples, exact: chance.exact});
  if (!ordinary.length) return take();
  if (observation.stockCount === 0) {
    // Every card is known: the exact endgame weighs the five-card move against every ordinary one; on equal value
    // (same result and point margin) the five-card move is preferred, as the owner asked.
    const isFive = cards => cards.length === 5 && five.cards.every(card => cards.includes(card));
    const candidates = [];
    const answer = solveEndgame(observation, {maxMs: 400, onCandidate: candidate => candidates.push(candidate)});
    review.status = `endgame-${answer.status}`;
    if (answer.status === 'exact') {
      const fiveValue = candidates.find(candidate => isFive(candidate.action.cards));
      review.endgame = {outcome: answer.outcome, pointMargin: answer.pointMargin, action: answer.action.cards,
        five: fiveValue ? {outcome: fiveValue.outcome, pointMargin: fiveValue.pointMargin} : null};
      if (isFive(answer.action.cards) ||
          fiveValue && fiveValue.outcome === answer.outcome && fiveValue.pointMargin === answer.pointMargin) return take();
    } else if (chance?.chance === 0) return take(); // the opponent cannot beat it: we take all ten cards
    review.chosen = 'ordinary';
    return chooseOrdinary(ordinary);
  }
  const best = chooseOrdinary(ordinary);
  const bestMethod = trace?.method;
  review.ordinary = best.cards;
  const result = planMidgame({...observation, value: {agreed: 1, lastProposer: null, pending: null}}, [five, best],
    {maxMs, maxSamples: 256, minSamples: 32, includeEvidence: true, seedSalt: 0x4d41});
  review.status = result.status;
  review.samples = result.samples;
  let useFive;
  if (result.status === 'estimated') {
    review.means = result.means.map(value => Math.round(value * 1000) / 1000);
    review.pointMeans = result.pointMeans.map(value => Math.round(value * 10) / 10);
    useFive = result.means[0] >= result.means[1];
  } else {
    // No play-out (no visible open trump, budget): win the ten cards more often than not.
    review.reason = result.reason;
    useFive = chance !== null && chance.chance < 0.5;
  }
  if (useFive) return take();
  review.chosen = 'ordinary';
  if (trace) trace.method = bestMethod;
  return best;
}

module.exports = {coverChance, chooseQuintet, COVER_SAMPLES, REVIEW_MS};
