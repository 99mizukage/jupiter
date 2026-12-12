'use strict';

const S = require('../outputs/trio-agent/simulator.cjs');
const L = require('./learned-policy.cjs');
const {classifyHand} = require('../outputs/trio-agent/combinations.cjs');
const {cardCode} = require('../outputs/trio-live/adapter.js');
const {Tracker} = require('../outputs/trio-live/tracker.js');
const {resolveResponse} = require('../outputs/trio-agent/response.cjs');
const {resolveQuintet} = require('../outputs/trio-agent/quintet.cjs');
const {resourceCost} = require('../outputs/trio-agent/strategy.cjs');
const {solveEndgame} = require('../outputs/trio-agent/endgame.cjs');
const {chooseLastDraw} = require('./arena-last-draw.cjs');
const {adviseRaise, chanceRaise, readOfferValue, offerButtonAction, chooseOfferResponse, guaranteedTrick,
  knownOpponentTrio, trioOfferDecision, ownTrio, ownTrioOfferDecision, ownMatchPoint, opponentTrioPossible} = require('./arena-raise.cjs');
const {RoundResults} = require('./arena-round-results.cjs');
const {reviewLead, nearLastDraw, midStockLead, playoutLeadReview} = require('./arena-lead-search.cjs');
const N = require('./neural-policy.cjs');
const {playoutView, playout, playoutStep, thinkWorld, evaluateCandidates, choosePlayoutMove, adaptiveStop} = require('./arena-playout.cjs');
const {createThinkerClient} = require('./arena-thinker-client.cjs'); // 0.2.59: the calculation in the hidden page
const {planMidgame, sampleWorld, observationSeed} = require('../outputs/trio-agent/midgame.cjs');
const {createOpponentHistory, summarizeBelief} = require('../outputs/trio-agent/opponent-belief.cjs');
const {chooseQuintet} = require('./arena-quintet.cjs');
const {reviewExhaustingLead} = require('./arena-exhausting.cjs'); // 0.2.74: a lead that empties the stock vs a counting opponent
const Pp = require('./arena-people.cjs'); // 0.2.74: the opponent of the play-outs moves like people

function readCards(raw) {
  const hand = [];
  const table = [];
  const taken = [[], []];
  let opponentCount = 0;
  let valid = true;
  for (const card of raw.cards) {
    if (card.active && card.owner === 'opponent' && card.location === 'hand') { opponentCount++; continue; }
    if (!card.visible || card.owner === 'table') continue;
    const code = cardCode(card.image);
    if (!code) { valid = false; continue; }
    if (card.active && card.location === 'middle') {
      table.push({...card, code});
    } else if (card.active && card.owner === 'player' && card.location === 'hand') {
      hand.push({...card, code});
    } else if (!card.active && card.location === 'middle') {
      if (!['0%', '100%'].includes(card.top)) valid = false;
      else taken[card.top === '100%' ? 0 : 1].push(code);
    }
  }
  const all = [...hand, ...table].map(card => card.code).concat(taken.flat());
  const accounted = all.length + opponentCount;
  const complete = valid && new Set(all).size === all.length &&
    raw.counts.every((count, index) => count === taken[index].length);
  // The page may leave the last stock count or a card-back in the DOM.
  // A complete 36-card partition is stronger evidence that stock is empty.
  const stock = complete && accounted === 36 ? 0 : raw.stock;
  valid = complete && Number.isInteger(stock) && stock >= 0 && stock <= 26 && stock % 2 === 0 && accounted + stock === 36;
  return {hand, table, taken, opponentCount, stock, valid};
}

function summarize(raw, tracker, now, cards = readCards(raw)) {
  const track = tracker.update({
    trump: raw.trump, counts: raw.counts,
    cards: raw.cards.map(card => ({...card, loc: card.location,
      visible: card.visible ? 'yes' : 'no', active: card.active ? 'yes' : 'no'}))
  }, raw.game, now);
  const known = new Set([...cards.hand, ...cards.table].map(card => card.code).concat(cards.taken.flat()));
  return {
    round: track.round, suits: track.suits, scores: cards.valid ? cards.taken.map(S.sum) : null,
    trump: raw.trump, stock: Number.isInteger(cards.stock) ? cards.stock : null, opponentCount: cards.opponentCount,
    matchScore: raw.matchScore ?? null,
    finalScores: completedCardScores(cards),
    opponentCards: cards.valid && cards.stock === 0
      ? S.deck.filter(code => !known.has(code))
      : null
  };
}

function completedCardScores(cards) {
  return cards.valid && cards.stock === 0 && !cards.hand.length && !cards.opponentCount && !cards.table.length
    ? cards.taken.map(S.sum) : null;
}

// A verified offer controller may supply the suspended card-play phase when
// the site hides its turn timer. Never infer a lead from an empty table alone.
function readPosition(raw, cards = readCards(raw), phase = null) {
  if (raw.handResult || raw.matchResult || !/^[SHDC]$/.test(raw.trump) || !cards.valid) return null;
  const {hand, table, taken, opponentCount, stock} = cards;
  const attack = table.filter(card => card.owner === 'opponent');
  const placed = table.filter(card => card.owner === 'player');
  const quintet = attack.length === 5 && opponentCount === 0 && table.length === attack.length + placed.length &&
    classifyHand(attack.map(card => card.code), raw.trump) === 'quintet' &&
    hand.length + placed.length === 5 && placed.every(card => card.code.endsWith(placed[0].code.slice(-1)));
  if (!hand.length || hand.length > 5 || opponentCount > 5 ||
      (!quintet && (table.length > hand.length || table.length === 5 || attack.length !== table.length))) return null;
  // The opponent's lead is already off their hand. A smaller hand is stable
  // only after the last draw, when helmh players had the same number of cards.
  if (!quintet && (hand.length !== opponentCount + table.length || stock > 0 && hand.length !== 5)) return null;

  const tablePhase = table.length ? 'response' : 'lead';
  phase ??= raw.ourTurn || quintet ? tablePhase : null;
  if (phase !== tablePhase) return null;
  const face = stock > 0 && cardCode(raw.openTrump?.image);
  const openTrump = face && face.endsWith(raw.trump) &&
    ![...hand, ...table].some(card => card.code === face) && !taken.some(pile => pile.includes(face)) ? face : null;
  const observation = {
    site: 'arena', player: 0, leader: phase === 'lead' ? 0 : 1, phase,
    hand: hand.map(card => card.code), opponentCount, stockCount: stock, trump: raw.trump, openTrump,
    scores: taken.map(S.sum), table: attack.length ? {player: 1, cards: attack.map(card => card.code)} : null,
    playedByPlayer: taken.map(pile => pile.slice()), played: taken.flat()
  };
  if (quintet) {
    observation.table.quintet = true;
    observation.defenderPlaced = placed.map(card => card.code);
  }
  // 0.2.46: our own five-card Trio or quintet. On our lead the site takes it as an ordinary move with all five cards
  // (owner, 21.11.2026). Through 0.2.45 such a hand returned null here: the helm sat out the turn timer and lost the
  // match on time (28 of 235 site matches, Trio-Stall-Analysis-2026-11-21).
  // 0.2.48: Trio (five trumps) is laid out on every turn of ours, in reply to the opponent's lead too: the site accepts all
  // five cards as the answer and counts an automatic win whatever the card points (owner, 21.11.2026). Playing on can
  // lose: the opponent may already hold 61, or higher trumps when ours are low (match m1 deal 3 answered A♥ 10♥
  // and won only because the opponent had 57).
  // 0.2.49: our own quintet keeps every ordinary move plus the five-card one — the five-card lead, or {type: 'quintet'}
  // over the opponent's lead (owner: like Trio, all five cards and the move button). decide() weighs them by the chance
  // that the opponent beats all five (arena-quintet.cjs); 0.2.46–0.2.48 forced it on our lead and never offered it
  // in reply.
  const combination = quintet ? null : classifyHand(observation.hand, raw.trump);
  const ownTrioMove = combination === 'trio'
    ? {type: phase === 'lead' ? 'lead' : 'play', player: 0, cards: observation.hand.slice()} : null;
  const ordinary = quintet || ownTrioMove ? []
    : S.legalActions({...observation, hands: [observation.hand, Array(opponentCount)], value: {agreed: 6}}, 0)
      .filter(action => ['lead', 'play'].includes(action.type));
  const legal = quintet ? [{type: 'play', player: 0, cards: observation.hand.slice()}]
    : ownTrioMove ? [ownTrioMove]
    : combination === 'quintet' && phase === 'response'
      ? [...ordinary, {type: 'quintet', player: 0, cards: observation.hand.slice()}] : ordinary;
  const signature = JSON.stringify([raw.game, phase, stock, raw.trump, openTrump,
    hand.map(card => [card.id, card.code]), table.map(card => [card.id, card.code]), taken]);
  return combination ? {observation, hand, legal, signature, combination} : {observation, hand, legal, signature};
}

function position(raw, cards = readCards(raw)) {
  if (cards.hand.some(card => !card.clickable || !card.id) ||
      new Set(cards.hand.map(card => card.id)).size !== cards.hand.length) return null;
  return readPosition(raw, cards);
}

// 0.2.49: after a tab refresh in the middle of a deal the site does not redraw the cards already taken (matches m2
// and m3: counters 12/6 and 18/2 with four taken cards on the page). readCards() rejects such a picture and the helm
// sat out the turn timer, losing the whole match (m3 at 7:4). This accepts exactly that picture — every visible card
// recognised, only taken cards missing, the totals adding up to 36 — so the helm can still move. Scores and played cards
// then miss the hidden taken cards: the model decides on what it sees, and searches that check the full history fall
// back to it. The page script uses this only after our turn has lasted a while (REFRESH_FALLBACK_MS).
function readRefreshPosition(raw, cards = readCards(raw)) {
  if (cards.valid || raw.handResult || raw.matchResult || !/^[SHDC]$/.test(raw.trump) || !Array.isArray(raw.counts)) return null;
  const hand = [], table = [], taken = [[], []];
  let opponentCount = 0;
  for (const card of raw.cards) {
    if (card.active && card.owner === 'opponent' && card.location === 'hand') { opponentCount++; continue; }
    if (!card.visible || card.owner === 'table') continue;
    const code = cardCode(card.image);
    if (!code) return null;
    if (card.active && card.location === 'middle') table.push({...card, code});
    else if (card.active && card.owner === 'player' && card.location === 'hand') hand.push({...card, code});
    else if (!card.active && card.location === 'middle') {
      if (!['0%', '100%'].includes(card.top)) return null;
      taken[card.top === '100%' ? 0 : 1].push(code);
    }
  }
  const all = [...hand, ...table].map(card => card.code).concat(taken.flat());
  if (new Set(all).size !== all.length) return null;
  const missing = raw.counts.map((count, index) => count - (taken[index]?.length ?? 0));
  if (missing.length !== 2 || missing.some(n => !Number.isInteger(n) || n < 0) || missing.every(n => n === 0)) return null;
  const stock = raw.stock;
  if (!Number.isInteger(stock) || stock < 0 || stock > 26 || stock % 2 ||
      all.length + opponentCount + stock + missing[0] + missing[1] !== 36) return null;
  const view = readPosition(raw, {hand, table, taken, opponentCount, stock, valid: true});
  if (!view) return null;
  view.observation.degraded = {missingTaken: missing};
  view.fallback = true;
  return view;
}

function fallbackPosition(raw, cards = readCards(raw)) {
  const view = readRefreshPosition(raw, cards);
  if (!view || view.hand.some(card => !card.clickable || !card.id) ||
      new Set(view.hand.map(card => card.id)).size !== view.hand.length) return null;
  return view;
}

function proveOfferLoss(raw, cards, trace, {exactMaxMs = 300} = {}) { // 0.2.40 (0.2.39: 150; 0.2.38: 60 ms)
  if (!cards.valid || cards.stock !== 0 || !/^[SHDC]$/.test(raw.trump)) return false;
  const {hand, table, taken, opponentCount} = cards;
  const handCodes = hand.map(card => card.code);
  const tableCodes = table.map(card => card.code);
  const played = taken.flat();
  const other = S.deck.filter(code => !handCodes.includes(code) && !tableCodes.includes(code) && !played.includes(code));
  // The leader may have put their entire hand on the table before the offer.
  if (other.length !== opponentCount || !table.length && (!handCodes.length || !other.length)) return false;
  const owner = table[0]?.owner;
  if (table.length && (!['player', 'opponent'].includes(owner) || table.some(card => card.owner !== owner) ||
      table.length === 5)) return false;
  const leader = owner === 'player' ? 0 : 1;
  // The offer can hide the real turn indicator. An empty table must lose
  // with either leader before we reject on the strength of this snapshot.
  const actors = table.length ? [1 - leader] : [0, 1];
  const scores = taken.map(S.sum);
  trace.offerEndgames = actors.map(player => {
    const result = solveEndgame({site: 'arena', player, leader: table.length ? leader : player,
      phase: table.length ? 'response' : 'lead', stockCount: 0, trump: raw.trump, scores, played,
      hand: player === 0 ? handCodes : other, opponentCount: player === 0 ? other.length : handCodes.length,
      table: table.length ? {player: leader, cards: tableCodes} : null}, {maxMs: exactMaxMs});
    return {player, ...result, helmOutcome: result.status === 'exact' ? (player === 0 ? result.outcome : -result.outcome) : null};
  });
  return trace.offerEndgames.every(result => result.helmOutcome === -1);
}

// 0.2.39 calibrated answer to an opponent's raise. Fitted on 360 site decisions (journals up to 2026-11-20 00:35,
// Trio-RaiseResponse-2026-11-20/rr-live-model.json; cross-validated naive gain +0.43 match points per match):
// P(we win the deal | accept) from the live sampled estimate plus stage, turn, card-score, stake and match-score features.
// Applies only where the model was fitted: the opponent raises before leading (empty table) or before answering our cards.
const OFFER_MODEL = Object.freeze({version: 'offer-model-v1', tau: 0.2, budgetMs: 900,
  weights: [-0.9406, 0.5869, 0.5984, -1.1841, 0.5594, -0.6987, 0.1767]});

function reviewOfferRisk(raw, cards, observation, offered, trace, opponentEvidence) {
  const {hand, table, taken, opponentCount, stock} = cards;
  if (table.some(card => card.owner !== 'player')) return legacyOfferRisk(raw, cards, observation, offered, trace, opponentEvidence);
  if (stock < 2 || !/^[SHDC]$/.test(raw.trump) || !Number.isInteger(offered)) return false;
  const openTrump = cardCode(raw.openTrump?.image);
  if (!openTrump?.endsWith(raw.trump)) return false;
  const o = {site: 'arena', player: 0, leader: table.length ? 0 : 1, phase: table.length ? 'response' : 'lead',
    hand: hand.map(card => card.code), opponentCount, stockCount: stock, trump: raw.trump, openTrump, scores: taken.map(S.sum),
    played: taken.flat(), playedByPlayer: taken, table: table.length ? {player: 0, cards: table.map(card => card.code)} : null,
    value: {agreed: offered, lastProposer: 1, pending: null}};
  if (hand.length + table.length !== 5 || opponentCount !== 5 || !hand.length || classifyHand(o.hand, o.trump)) return false;
  const result = planMidgame(o, [], {maxMs: OFFER_MODEL.budgetMs, maxSamples: 96, minSamples: 48, includeEvidence: true, opponentActs: true});
  const estimate = {status: result.status, samples: result.samples};
  trace.offerRisk = {scope: OFFER_MODEL.version, tau: OFFER_MODEL.tau, estimate};
  if (result.status !== 'estimated') return false;
  const win = result.evidence.filter(values => values[0] === 1).length / result.samples;
  const loss = result.evidence.filter(values => values[0] === 0).length / result.samples;
  const sampled = Math.min(0.98, Math.max(0.02, win + Math.max(0, 1 - win - loss) / 2));
  const match = Array.isArray(raw.matchScore) && raw.matchScore.length === 2 && raw.matchScore.every(Number.isInteger)
    ? (raw.matchScore[0] - raw.matchScore[1]) / 10 : 0;
  const x = [1, Math.log(sampled / (1 - sampled)), stock / 26, table.length ? 1 : 0, (o.scores[0] - o.scores[1]) / 60, offered - 2, match];
  const chance = 1 / (1 + Math.exp(-x.reduce((sum, value, i) => sum + value * OFFER_MODEL.weights[i], 0)));
  Object.assign(estimate, {win, loss, sampledChance: sampled, calibratedChance: chance});
  trace.offerRisk.calibrated = true;
  // 0.2.72 (owner, 10.12.2026, Trio-MatchPoint-2026-12-10/CORRECTION.md): at our 10 points, when a refusal takes the opponent to
  // 10 as well (10:9 at x2), 10:10 follows where the helm must accept, so accepting now pays only from the deal-win share q.
  // Not at 10:8 and below: people raise every deal at our 10, and there the threshold is far lower (current rule kept).
  if (Array.isArray(raw.matchScore) && raw.matchScore[0] === MATCH_TARGET - 1 && raw.matchScore[1] + offered - 1 === MATCH_TARGET - 1) {
    trace.offerRisk.matchPointQ = MATCH_POINT_Q;
    if (chance >= OFFER_MODEL.tau && sampled < MATCH_POINT_Q) trace.offerRisk.matchPointRefusal = true;
  }
  return chance < OFFER_MODEL.tau || trace.offerRisk.matchPointRefusal === true;
}
const MATCH_POINT_Q = 0.61; // 0.2.68+ deals won against people, 09.12.2026

function legacyOfferRisk(raw, cards, observation, offered, trace, opponentEvidence) {
  // Restrict the first deployment to late, complete snapshots. Without a
  // verified leader on an empty table, require the same result for either turn.
  if (cards.stock < 2 || cards.stock > 8 || !/^[SHDC]$/.test(raw.trump)) return false;
  const openTrump = cardCode(raw.openTrump?.image);
  if (!openTrump?.endsWith(raw.trump)) return false;
  const {hand, table, taken, opponentCount, stock} = cards;
  if (table.length >= 5 || table.some(card => card.owner !== table[0].owner || !['player','opponent'].includes(card.owner))) return false;
  const actors = observation ? [0] : table.length ? [table[0].owner === 'player' ? 1 : 0] : [0, 1];
  const deadline = Date.now() + 450;
  const estimates = [];
  trace.offerRisk = {estimates, scope: 'sampled-fixed-multiplier', lossThreshold: 0.95};
  for (const actor of actors) {
    const o = {site: 'arena', player: 0, leader: table.length ? 1 - actor : actor,
      phase: table.length ? 'response' : 'lead', hand: hand.map(card => card.code), opponentCount,
      stockCount: stock, trump: raw.trump, openTrump, scores: taken.map(S.sum), played: taken.flat(),
      playedByPlayer: taken, table: table.length ? {player: 1 - actor, cards: table.map(card => card.code)} : null,
      value: {agreed: offered, lastProposer: 1, pending: null}, opponentEvidence};
    const ourCount = hand.length + (o.table?.player === 0 ? table.length : 0);
    const theirCount = opponentCount + (o.table?.player === 1 ? table.length : 0);
    if (ourCount !== 5 || theirCount !== 5 || !hand.length || classifyHand(o.hand, o.trump)) return false;
    const legal = actor === 0 ? S.legalActions({...o, hands: [o.hand, Array(opponentCount)]}, 0) : [];
    const result = planMidgame(o, legal, {maxMs: Math.max(0, (deadline - Date.now()) / (actors.length - estimates.length)),
      maxSamples: 96, minSamples: 48, includeEvidence: true, opponentActs: actor === 1});
    const candidates = result.actions?.map((action, index) => {
      const win = result.evidence.filter(values => values[index] === 1).length / result.samples;
      const loss = result.evidence.filter(values => values[index] === 0).length / result.samples;
      return {action, win, loss, draw: Math.max(0, 1 - win - loss)};
    });
    estimates.push({actor, status: result.status, samples: result.samples, candidates});
  }
  return estimates.every(e => e.candidates?.length && e.candidates.every(c => c.loss >= 0.95));
}

// 0.2.50 (owner, 21.11.2026): a refusal hands the opponent the previously agreed value. When that already reaches the
// match target the match is lost on the spot, so the helm accepts whatever the cards say: accepting can only lose the same
// match, and may win the deal. (Trio-Loss-Analysis-2026-11-21: the Base helm refused at 4:10 in match m4 and lost
// the match at once; the new network accepted its three such raises only because their chances happened to be above
// 20 %.) Matches are played to 11 points: 10:10 and 9:10 occur and play on, nobody ever reached 11 mid-match.
const MATCH_TARGET = 11;
function refusalLosesMatch(matchScore, offered) {
  return Array.isArray(matchScore) && matchScore.length === 2 && matchScore.every(n => Number.isInteger(n) && n >= 0) &&
    matchScore[0] < MATCH_TARGET && matchScore[1] < MATCH_TARGET && Number.isInteger(offered) && offered >= 2 && offered <= 6 &&
    matchScore[1] + offered - 1 >= MATCH_TARGET;
}

function decideOfferFromSnapshot(raw, cards, observation, offered, available, trace, elapsedMs, opponentEvidence = null) {
  const decision = decideOfferCore(raw, cards, observation, offered, available, trace, elapsedMs, opponentEvidence);
  // 0.2.58 (owner, 28.11.2026): at our own match point (our match score + offered >= 11) accept instead of a counter-raise,
  // whatever proposed it (own Trio, a proven win): a won deal already wins the match.
  if (decision.action === 'counter' && ownMatchPoint(raw.matchScore, offered) && available.includes('accept')) {
    trace.ownMatchPoint = {matchScore: raw.matchScore, insteadOf: 'counter', method: trace.method ?? null};
    return {...decision, action: 'accept', points: offered};
  }
  if (decision.reason === 'waiting-for-complete-snapshot' || ['accept', 'counter'].includes(decision.action) ||
      !refusalLosesMatch(raw.matchScore, offered) || !available.includes('accept')) return decision;
  trace.matchPoint = {matchScore: raw.matchScore, target: MATCH_TARGET, insteadOf: decision.action ?? null, reason: decision.reason ?? null};
  trace.method = 'match-point-accept';
  return {action: 'accept', points: offered, outcome: decision.outcome ?? null, reason: 'refusal-loses-match'};
}

function decideOfferCore(raw, cards, observation, offered, available, trace, elapsedMs, opponentEvidence = null) {
  // Do not turn an incomplete animation frame into consent to higher stakes.
  if (!cards.valid) {
    trace.method = 'incomplete-offer-snapshot';
    return elapsedMs < 1500 ? {action: null, reason: 'waiting-for-complete-snapshot'}
      : {action: available.includes('refuse') ? 'refuse' : null, reason: 'unverified-offer-position'};
  }
  // 0.2.48: our own Trio on the card snapshot wins on our next move (see ownTrio in arena-raise.cjs), also when the
  // position before the offer was not confirmed or the opponent already holds 61. Not over an opposing quintet.
  if (Number.isInteger(offered) && offered >= 2 && offered <= 6 && cards.table.length < 5 &&
      ownTrio(cards.hand.map(card => card.code), raw.trump)) return ownTrioOfferDecision(offered, available, trace);
  if (Number.isInteger(offered) && offered >= 2 && offered <= 6 && cards.stock === 0) {
    const owner = cards.table[0]?.owner;
    if (!owner || ['player', 'opponent'].includes(owner) && cards.table.every(card => card.owner === owner)) {
      const opposingTrio = knownOpponentTrio({hand: cards.hand.map(card => card.code), played: cards.taken.flat(),
        trump: raw.trump, stockCount: cards.stock, opponentCount: cards.opponentCount,
        table: owner ? {player: owner === 'opponent' ? 1 : 0, cards: cards.table.map(card => card.code)} : null});
      if (opposingTrio) return trioOfferDecision(opposingTrio, true, offered - 1, available, trace);
    }
  }
  const scores = cards.taken.map(S.sum);
  let decision = chooseOfferResponse(observation, offered, available, trace, scores);
  if (decision.reason !== 'outcome-unproven') return decision;
  if (scores[0] >= 61) {
    delete trace.fallback;
    delete trace.reason;
    // 0.2.61: the opponent raises against our 61 while he may hold or still collect a Trio (opponentTrioPossible in
    // arena-raise.cjs): refuse. All four answers of match m5 deal 9 were made on this path (6 points lost).
    const face = cards.stock > 0 ? cardCode(raw.openTrump?.image) : null;
    const trioRisk = opponentTrioPossible({hand: cards.hand.map(card => card.code), played: cards.taken.flat(),
      table: cards.table.length ? {cards: cards.table.map(card => card.code)} : null, trump: raw.trump,
      openTrump: face && face.endsWith(raw.trump) ? face : null, stockCount: cards.stock, opponentCount: cards.opponentCount});
    if (trioRisk) {
      trace.method = 'secured-61-snapshot-trio-risk';
      trace.trioRisk = {unseenTrumps: trioRisk};
      return {action: available.includes('refuse') ? 'refuse' : null, points: offered - 1, outcome: null, reason: 'secured-61-trio-risk'};
    }
    trace.method = 'secured-61-snapshot';
    return {action: available.includes('accept') ? 'accept' : null, outcome: 1, reason: 'secured-61'};
  }
  if (proveOfferLoss(raw, cards, trace)) {
    delete trace.fallback;
    delete trace.reason;
    trace.method = 'endgame-offer-snapshot';
    return {action: available.includes('refuse') ? 'refuse' : null, outcome: -1, reason: 'proven-endgame-loss'};
  }
  // An exhausted budget or unsupported endgame is not evidence that accepting
  // is safe. Keep the opening-deal policy for complete positions with stock.
  if (cards.stock === 0 && (!trace.offerEndgames?.length || trace.offerEndgames.some(r => r.status !== 'exact'))) {
    delete trace.fallback;
    trace.method = 'unresolved-endgame-offer';
    return {action: available.includes('refuse') ? 'refuse' : null, reason: 'unresolved-endgame-offer'};
  }
  if (decision.action === 'accept' && reviewOfferRisk(raw, cards, observation, offered, trace, opponentEvidence) && available.includes('refuse')) {
    delete trace.fallback;
    const calibrated = trace.offerRisk?.calibrated === true;
    if (trace.offerRisk?.matchPointRefusal) {
      trace.method = 'match-point-offer-risk';
      return {action: 'refuse', reason: 'match-point-below-q'};
    }
    trace.method = calibrated ? 'calibrated-offer-risk' : 'sampled-offer-risk';
    return {action: 'refuse', reason: calibrated ? 'calibrated-loss-risk' : 'high-estimated-loss-risk'};
  }
  return decision;
}

function decide(raw, model, cachedView = null, opponentEvidence = null, options = {}) { // 0.2.59: options go to chooseAction
  // Recheck the current controls even when a caller supplies a cached analysis. 0.2.49: a cached refresh-fallback view is
  // rechecked the same way (fallbackPosition).
  const view = cachedView?.fallback ? fallbackPosition(raw) : position(raw);
  if (!view || cachedView && cachedView.signature !== view.signature ||
      !view.legal.length || (!view.observation.table?.quintet && view.hand.some(card => card.selected))) return null;
  const started = performance.now();
  const decision = {legalCount: view.legal.length};
  if (view.fallback) decision.refreshFallback = {missingTaken: view.observation.degraded.missingTaken};
  if (opponentEvidence) view.observation.opponentEvidence = opponentEvidence;
  // 0.2.46: our own Trio on our lead — all five cards at once, without the model (see readPosition).
  // 0.2.48: our Trio in reply to the opponent's lead as well (method own-trio-response).
  // 0.2.49: our own quintet — the five-card move weighed against the best ordinary move (arena-quintet.cjs).
  const lead = view.observation.phase === 'lead';
  const own = view.combination === 'trio';
  if (view.combination) decision.ownCombination = {kind: view.combination, phase: view.observation.phase};
  if (own) decision.method = lead ? 'own-trio' : 'own-trio-response';
  const action = own ? view.legal[0]
    : view.combination === 'quintet' && !view.fallback
      ? chooseQuintet(view.observation, view.legal, decision, actions => chooseAction(model, view.observation, actions, decision, options))
      : chooseAction(model, view.observation, view.legal.filter(move => move.type !== 'quintet'), decision, options);
  if (view.observation.stockCount > 0 && view.observation.openTrump && !view.observation.table?.quintet) {
    const o = {...view.observation, value: {agreed: 6, lastProposer: null, pending: null}};
    try { decision.opponentBelief = summarizeBelief(o, action, sampleWorld, S.random(observationSeed(o))); }
    catch { decision.opponentBelief = null; }
  }
  decision.calculationMs = performance.now() - started;
  return {view, action, decision, ids: action.cards.map(code => view.hand.find(card => card.code === code).id)};
}

function compareTrumpUse(a, b, trump) {
  // Each rank's bit outweighs all lower ranks combined.
  const spent = cards => cards.reduce((mask, card) => card.endsWith(trump)
    ? mask | (1 << (S.deck.indexOf(card) % 9)) : mask, 0);
  return spent(a.cards) - spent(b.cards);
}

function equivalentWinningResponse(observation, fallback, ranked) {
  const byRank = cards => cards.map(card => S.deck.indexOf(card)).sort((a, b) => a - b);
  const original = byRank(fallback.cards);
  const accounted = new Set([...(observation.played ?? observation.playedByPlayer?.flat() ?? []),
    ...observation.hand, ...observation.table.cards]);
  let best = fallback;
  for (const {action, win} of ranked) {
    if (!win || action.cards.length !== original.length || S.sum(action.cards) <= S.sum(best.cards)) continue;
    const equivalent = byRank(action.cards).every((rank, i) => {
      const previous = original[i];
      return Math.floor(rank / 9) === Math.floor(previous / 9) &&
        S.deck.slice(Math.min(rank, previous) + 1, Math.max(rank, previous)).every(card => accounted.has(card));
    });
    if (equivalent) best = action;
  }
  return best;
}

function reviewScoringTrump(observation, fallback, ranked, trace, maxMs = 2200) {
  const {trump, openTrump, stockCount} = observation;
  if (stockCount <= 2 || !openTrump?.endsWith(trump)) return fallback;
  const open = S.deck.indexOf(openTrump);
  const accounted = new Set([...observation.hand, ...(observation.played ?? []), ...observation.table.cards]);
  const alternatives = ranked.filter(({action, win}) => {
    if (!win) return false;
    const spent = fallback.cards.filter(card => !action.cards.includes(card));
    const added = action.cards.filter(card => !fallback.cards.includes(card));
    if (spent.length !== 1 || added.length !== 1 || !spent[0].endsWith(trump) || !added[0].endsWith(trump)) return false;
    const from = S.deck.indexOf(spent[0]);
    const to = S.deck.indexOf(added[0]);
    return from < open && open < to && S.sum(added) > S.sum(spent) &&
      S.deck.slice(from + 1, to).every(card => card === openTrump || accounted.has(card));
  }).map(({action}) => action);
  if (!alternatives.length) return fallback;
  const result = planMidgame({...observation, value: {agreed: 1, lastProposer: null, pending: null}},
    [fallback, ...alternatives], {maxSamples: 1024 * T15_CAP, minSamples: 96, maxMs, includeEvidence: true,
      stopAfterSample: evidence => evidence.length % 64 === 0 && t15Stop(evidence, 0)}); // 0.2.40: 2200 ms (0.2.39: 512 / 1300; 0.2.38: 256 / 650 ms)
  if (result.status !== 'estimated') return fallback;
  const best = result.means.indexOf(Math.max(...result.means));
  const gain = result.means[best] - result.means[0];
  const variance = result.evidence.reduce((sum, values) => sum + (values[best] - values[0] - gain) ** 2, 0);
  const change = best > 0 && gain >= Math.max(T15_RULE.minGain, T15_RULE.z * Math.sqrt(variance / (result.samples * (result.samples - 1))));
  if (trace) trace.responseSearch = {samples: result.samples, actions: result.actions, scores: result.means, gain, changed: change};
  if (change && trace) trace.method = 'sampled-response-review';
  return change ? result.actions[best] : fallback;
}

// 0.2.41: the response reviews share the longest single 0.2.40 review envelope (2.4 s from the start of the decision),
// so a turn that triggers helmh the scoring-trump review and the exhausting-trick review still stays under 3 s.
const RESPONSE_REVIEW_MS = 2400;
// 0.2.51: the lead play-out check gets the same single-review envelope (2.4 s from the start of the decision).
const LEAD_REVIEW_MS = 2400;
// 0.2.64 (stage 1 of the 30.11 plan; the Think-15b search of Trio-Think15-2026-11-28 with a 3 s envelope): one thinking
// envelope THINK_MS per decision instead of 2.4 s. Every fixed 0.2.58 budget is scaled by THINK_MS / 2400, every world /
// sample cap is x16, every lead and plain answer at stock >= 3 is checked by play-outs, a move is switched at 1 pp and 2.0 SE
// (was 3 pp and 1.64 SE), and the checks stop adaptively. PARALLEL_SCALE: see playoutCheckMs.
const envNumber = name => (typeof process !== 'undefined' && Number(process.env?.[name])) || 0;
let THINK_MS = envNumber('TRIO_THINK_MS') || 3000;
let PARALLEL_SCALE = envNumber('TRIO_PARALLEL_SCALE') || 1;
function setThinkBudget(ms) { if (!(Number.isFinite(ms) && ms >= 100)) throw Error('bad think budget'); THINK_MS = ms; }
function setParallelScale(x) { if (!(Number.isFinite(x) && x >= 1)) throw Error('bad parallel scale'); PARALLEL_SCALE = x; }
const getThinkBudget = () => THINK_MS;
const thinkScale = () => THINK_MS / 2400;
// The play-out check of leads and plain answers: what is left of the envelope, x PARALLEL_SCALE. On the site the hidden page
// spreads this check over 4 workers (scale 1); the one-thread simulator emulates them with the measured speed-up.
const playoutCheckMs = startedAt => Math.max(0, THINK_MS - (Date.now() - startedAt)) * PARALLEL_SCALE;
const T15_CAP = 16, T15_RULE = {minGain: .01, z: 2};
// 0.2.68: a better move is played from one standard error on (0.2.64: two). In the 07.12 series the helm saw the better move and
// kept the worse one in 47 of 819 decisions. The stop keeps two errors, so a check uses as many worlds as before.
// core-1212 (patch B, 12.12.2026): the switch needs one standard error, no 1 pp floor (the review of 12.12: 10 such moves were
// kept, the reference found the other move better in 6 and worse in none); a check may use 4x the worlds while time is left
// (the A-heart answer of 12.12 stopped at 4 096 worlds with 3.7 s left). The stop rule is unchanged.
const T15_SWITCH = {minGain: 0, z: 1}, T15_CHECK_WORLDS = 1024 * T15_CAP; // 0.2.74: {minGain: .01, z: 1}, 256 * T15_CAP
const t15Choose = (result, current) => choosePlayoutMove(result, current, T15_SWITCH);
const t15Stop = (evidence, current) => adaptiveStop(evidence, current, T15_RULE);
// The hidden page of the site version replaces the play-out check (leads and plain answers) with its worker-pool version.
let leadReviewOverride = null;
function setLeadReviewOverride(fn) { leadReviewOverride = typeof fn === 'function' ? fn : null; }
// T15b: the same play-out check for a plain answer; its numbers go to trace.answerPlayouts.
function playoutAnswerReview(observation, legal, current, trace, policy, limits) {
  const inner = {};
  const chosen = (leadReviewOverride || playoutLeadReview)(observation, legal, current, inner, policy, limits);
  if (trace) {
    if (inner.leadPlayouts) trace.answerPlayouts = inner.leadPlayouts;
    if (inner.method === 'playout-lead-review') trace.method = 'playout-answer-review';
  }
  return chosen;
}

// 0.2.51: the continuation of a play-out — helmh sides move like this controller without reviews (the decision audit's
// oracle B). The network is compiled once per check: same scores, about twice as fast (neural-policy compile()).
function playoutPolicy(model) {
  const fast = model?.format === N.format ? N.compile(model) : model;
  return (state, player) => {
    const legal = S.legalActions(state, player).filter(action => action.cards).map(action => ({...action, player: 0}));
    return chooseAction(fast, playoutView(state, player), legal, undefined, {rolloutReviews: false, exactMaxMs: 0});
  };
}

// 0.2.58 (owner, 28.11.2026: "from A-9-6 the helm gives the 9 although it holds the 6"; match m6: QH led, the helm
// gave 9C holding 6C): when our answer loses the trick, a plain zero-point card (6-9) in it is replaced by the lowest plain
// zero-point card of the same suit that stays in the hand. The opponent gets the same trick and the same points, and we
// keep the higher card, which beats everything the lower one beats (combinations depend on suits only). Journals
// 13.11–28.11: 103 of 4707 losing answers gave the higher card. Only for real moves: play-outs keep the 0.2.57 policy.
function lowerEqualDiscard(observation, action, legal, trace) {
  const {trump, table, site, hand} = observation;
  if (!table?.cards?.length || table.quintet || !Array.isArray(hand) || !Array.isArray(action?.cards)) return action;
  const loses = cards => resolveResponse({lead: table.cards, response: cards, trump, site}).winner !== 'responder';
  if (!loses(action.cards)) return action;
  let cards = action.cards.slice();
  for (const card of action.cards) {
    if (card.endsWith(trump) || S.points(card) !== 0) continue;
    const suit = card.slice(-1), at = S.deck.indexOf(card);
    const lower = hand.filter(other => other.slice(-1) === suit && S.points(other) === 0 && !cards.includes(other) && S.deck.indexOf(other) < at)
      .sort((a, b) => S.deck.indexOf(a) - S.deck.indexOf(b));
    if (!lower.length) continue;
    const next = cards.map(other => other === card ? lower[0] : other);
    if (loses(next)) cards = next;
  }
  if (cards.every((card, i) => card === action.cards[i])) return action;
  const match = legal.find(move => move.type === action.type && move.cards.length === cards.length && move.cards.every(card => cards.includes(card)));
  if (!match) return action;
  if (trace) trace.lowerDiscard = {original: action.cards, selected: match.cards, method: trace.method ?? null};
  return match;
}

function chooseAction(model, observation, legal, trace, options = {}) {
  const chosen = chooseActionCore(model, observation, legal, trace, options);
  if (options.rolloutReviews === false) return chosen;
  const action = observation.phase === 'response' ? lowerEqualDiscard(observation, chosen, legal, trace) : chosen;
  if (trace) trace.winChance = moveChance(model, observation, action, trace);
  return action;
}

// 0.2.69: the chance to win the deal with the chosen move, for our own raise (chanceRaise in arena-raise.cjs). The check that chose
// the move already measured it; a move no check measured gets its own play-outs, at most 256 worlds or 400 ms. null: unknown.
function moveChance(model, observation, action, trace) {
  if (!(observation.stockCount >= 2) || !observation.openTrump || observation.table?.quintet || action.type === 'quintet' ||
      trace.method === 'guaranteed-61') return null; // a proven win raises on its own
  const cards = trace.lowerDiscard?.original ?? action.cards; // the equal lower card is never worth less
  const {exhaustingTrick: last, lastDraw} = trace;
  const check = [trace.leadPlayouts, trace.answerPlayouts].find(entry => entry?.status === 'estimated');
  for (const [source, entry, values, worlds] of [['playouts', check, check?.means, check?.worlds], ['exhausting-trick', last, last?.scores, last?.samples]]) {
    const index = values ? entry.actions.findIndex(other => other.length === cards.length && other.every(card => cards.includes(card))) : -1;
    if (index >= 0) return {chance: values[index], worlds, source};
  }
  if (lastDraw?.status === 'realistic') return {chance: Math.round(lastDraw.chance * 1000) / 1000, worlds: lastDraw.worlds, source: 'last-draw'};
  const view = {...observation, value: {agreed: 1, lastProposer: null, pending: null}}, me = view.player, policy = playoutPolicy(model);
  const rng = S.random(observationSeed(view) ^ 0x269), deadline = Date.now() + 400;
  let worlds = 0, won = 0;
  try {
    for (let i = 0; i < 256 && Date.now() < deadline; i++) {
      const result = playout(playoutStep(thinkWorld(view, rng, i), {...action, player: me}), me, policy);
      if (result) { worlds++; won += result.win; }
    }
  } catch { return null; } // an incomplete history after a page refresh
  return worlds < 48 ? null : {chance: Math.round(won / worlds * 1000) / 1000, worlds, source: 'single-move'};
}

function chooseActionCore(model, observation, legal, trace, {rolloutReviews = true, exactMaxMs = 400} = {}) { // 0.2.40 (0.2.39: 200; 0.2.38: 80 ms)
  const startedAt = Date.now();
  const {trump} = observation;
  if (observation.table?.quintet) {
    if (trace) {
      trace.method = 'quintet-response';
      trace.trick = resolveQuintet({attack: observation.table.cards, defenderHand: observation.hand,
        defenderPlaced: observation.defenderPlaced, trump});
    }
    return legal[0];
  }
  const conserve = (a, b) => compareTrumpUse(a, b, trump);
  if (observation.stockCount === 0 && observation.played && legal.length > 1) {
    const candidates = [];
    const answer = solveEndgame(observation, {maxMs: exactMaxMs, preferAction: conserve,
      onCandidate: candidate => candidates.push(candidate)});
    if (trace) trace.endgame = {...answer, candidates, tieBreak: 'preserve-high-trumps'};
    if (answer.status === 'exact') {
      const legalMatch = candidate => legal.find(move => move.type === candidate.type && move.cards.length === candidate.cards.length &&
        move.cards.every(card => candidate.cards.includes(card)));
      let action = legalMatch(answer.action);
      if (action) {
        if (observation.phase === 'response') {
          const equalWinners = candidates.filter(candidate => candidate.outcome === answer.outcome &&
            candidate.pointMargin === answer.pointMargin).map(candidate => legalMatch(candidate.action)).filter(Boolean)
            .map(move => ({action: move, win: resolveResponse({lead: observation.table.cards, response: move.cards,
              trump, site: observation.site, action: move.type}).winner === 'responder'}));
          if (equalWinners.some(entry => entry.win && entry.action === action)) {
            const preferred = equivalentWinningResponse(observation, action, equalWinners);
            if (trace && preferred !== action) trace.endgame.tieBreak = 'equal-endgame-more-trick-points';
            action = preferred;
          }
        }
        if (trace) trace.method = 'exact-endgame';
        return action;
      }
    }
  }
  const proof = guaranteedTrick(observation, legal.slice().sort(conserve), trace);
  if (proof) {
    if (trace) trace.method = 'guaranteed-61';
    return proof;
  }
  const modelChoice = (actions, field) => L.choose(model, observation, actions,
    trace ? scores => { trace[field] = scores; } : undefined);
  const reviewLastDraw = (fallback, maxMs) => {
    if (!rolloutReviews) return fallback;
    const selected = chooseLastDraw(observation, legal.slice().sort(conserve), fallback, maxMs, trace,
      {reply: state => replyByModel(model, state), sampled: {maxMs: 900 * thinkScale(), maxSamples: 256 * T15_CAP}});
    const status = trace?.lastDraw?.status;
    if (status === 'evaluated' || status === 'sampled' || status === 'realistic') trace.method = 'last-draw-search';
    if (status === 'trio-avoidance') trace.method = 'last-draw-trio-avoidance';
    return status === 'realistic' ? peopleLastDraw(selected) : selected;
  };
  // core-1212 (patch A, 12.12.2026): the stock-2 lead search assumes an opponent who counts every card. When it cannot separate
  // the best leads (equal value), or every lead loses to such an opponent (chance < 0.10), the play of people decides: those
  // leads are compared by play-outs where the opponent moves by the model of people, on the time left of the envelope.
  const peopleLastDraw = selected => {
    const ld = trace.lastDraw, values = ld.candidates.map(c => c.outcomeSum + (c.countingSum ?? 0)), top = Math.max(...values);
    const set = (ld.chance < .1 ? ld.candidates : ld.candidates.filter((_, i) => values[i] > top - 1e-9)).map(c => c.action);
    const current = set.indexOf(selected);
    if (set.length < 2 || current < 0) return selected;
    const pilot = playoutPolicy(model);
    const result = evaluateCandidates({...observation, value: {agreed: 1, lastProposer: null, pending: null}}, set,
      Pp.twoSided(pilot, Pp.people(model, pilot), observation.player),
      {maxMs: Math.max(0, THINK_MS - (Date.now() - startedAt)), minWorlds: 64, maxWorlds: 256 * T15_CAP, stop: evidence => t15Stop(evidence, current)});
    ld.people = {status: result.status, worlds: result.worlds ?? 0, set: set.map(a => a.cards),
      means: (result.means ?? []).map(m => Math.round(m * 1000) / 1000)};
    if (result.status !== 'estimated') return selected;
    const pick = choosePlayoutMove(result, current, {minGain: 0, z: 0});
    ld.people.changed = pick.changed;
    if (pick.changed) trace.method = 'last-draw-people';
    return set[pick.index];
  };
  if (observation.phase !== 'response') {
    if (trace) trace.method = 'learned-lead';
    const action = modelChoice(legal, 'modelScores');
    const cheap = action.cards.some(card => card.endsWith(trump)) ? legal.filter(move => move.cards.length === 1 &&
      !move.cards[0].endsWith(trump) && S.sum(move.cards) === 0) : [];
    let fallback = action;
    if (cheap.length) {
      if (trace) trace.method = 'preserve-trumps-cheap-lead';
      fallback = modelChoice(cheap, 'cheapLeadScores');
    }
    if (observation.stockCount === 2 && observation.openTrump) return reviewLastDraw(fallback, 2000 * thinkScale()); // 0.2.40 (0.2.39: 1200; 0.2.38: 600)
    // 0.2.51: every lead at stock 3–11, the cheap-lead shortcut included, is checked by play-outs (playoutLeadReview).
    // If that check cannot run (an incomplete history, say), the move stays the model's: the older search needs the same
    // sampled worlds and the time is spent.
    if (rolloutReviews && observation.stockCount > 2 && Boolean(observation.openTrump)) { // 0.2.64 (T15): early leads too
      const checked = (leadReviewOverride || playoutLeadReview)(observation, legal, fallback, trace, playoutPolicy(model),
        {maxMs: playoutCheckMs(startedAt), maxWorlds: T15_CHECK_WORLDS, screenWorlds: 24 * T15_CAP, choose: t15Choose, stop: t15Stop});
      // 0.2.74 (owner, match m7 deal 12): a lead that empties the stock is checked against an opponent who counts the cards.
      const pilot = playoutPolicy(model);
      return reviewExhaustingLead(observation, legal, checked ?? fallback, trace, Pp.twoSided(pilot, Pp.people(model, pilot), observation.player), {maxMs: 1500});
    }
    // 0.2.45: at stock 4 the cheap-lead shortcut is checked by search as well (see nearLastDraw).
    return (cheap.length && !nearLastDraw(observation)) || !rolloutReviews ? fallback : reviewLead(observation, legal, fallback, trace);
  }
  const {table, site, stockCount} = observation;
  const ranked = legal.map(action => {
    const result = resolveResponse({lead: table.cards, response: action.cards, trump, site});
    const trumps = action.cards.filter(card => card.endsWith(trump));
    const win = result.winner === 'responder';
    return {action, win, giveaway: win ? 0 : result.points,
      trumpCount: trumps.length, trumpCost: resourceCost(trumps, trump, stockCount)};
  });
  const compare = (a, b) => Number(b.win) - Number(a.win) || a.giveaway - b.giveaway ||
    a.trumpCount - b.trumpCount || conserve(a.action, b.action) || a.trumpCost - b.trumpCost;
  ranked.sort(compare);
  const best = ranked.filter(candidate => compare(candidate, ranked[0]) === 0).map(candidate => candidate.action);
  if (trace) {
    trace.responseCandidates = ranked;
    trace.method = 'trick-response';
  }
  // Keep a high trump for a scoring trick when yielding costs no card points.
  const winning = ranked[0];
  const modelFallback = modelChoice(best, 'modelScores');
  // 0.2.41 (owner rule, match m8 move 1): when several non-trump answers win the trick equally and the higher one
  // carries >= 7 more card points (ace/ten vs a lower card), capture with the higher card: it banks the points now
  // and keeps the lower card of the suit for a later lead instead of forcing a trump lead.
  const high = winning.win ? highestPlainCapture(best, trump) : null;
  const fallback = high && S.sum(high.cards) - S.sum(modelFallback.cards) >= 7 ? high : modelFallback;
  if (trace && fallback !== modelFallback) {
    trace.method = 'bank-high-capture';
    trace.capture = {model: modelFallback.cards, selected: fallback.cards, extraPoints: S.sum(fallback.cards) - S.sum(modelFallback.cards)};
  }
  const preferred = winning.win ? equivalentWinningResponse(observation, fallback, ranked) : fallback;
  // 0.2.68: the answer of a rule is checked like a plain one and stays unless the play-outs find a better move (owner's rule:
  // "unless a calculation proves otherwise"). 0.2.67 played such answers unchecked; they were the four costliest errors of 07.12.
  // A trick that empties the stock keeps its own check below.
  // 0.2.41: a k-card trick with 2 < stock <= 2k empties the stock and the trick loser draws the open trump last.
  const exhausting = rolloutReviews && stockCount > 2 && stockCount <= 2 * table.cards.length && Boolean(observation.openTrump);
  const checks = rolloutReviews && !exhausting && stockCount > 2 && Boolean(observation.openTrump) && legal.length > 1;
  const checkAnswer = current => playoutAnswerReview(observation, legal, current, trace, playoutPolicy(model),
    {maxMs: playoutCheckMs(startedAt), maxWorlds: T15_CHECK_WORLDS, screenWorlds: 24 * T15_CAP, choose: t15Choose, stop: t15Stop}) ?? current;
  if (stockCount > 0 && table.cards.length === 1 && S.sum(table.cards) === 0 &&
      winning.win && preferred.cards.some(card => card.endsWith(trump) && S.points(card) > 0)) {
    const freeDiscards = ranked.filter(entry => !entry.win && !entry.giveaway && !entry.trumpCount);
    if (freeDiscards.length) {
      if (trace) trace.method = 'preserve-high-trump-zero-point-response';
      const discard = modelChoice(freeDiscards.map(entry => entry.action), 'modelScores');
      return checks ? checkAnswer(discard) : reviewLastDraw(discard, 1600 * thinkScale()); // 0.2.64 (T15) scaled; 0.2.40: 1600
    }
  }
  if (trace && preferred !== fallback) {
    trace.method = 'equivalent-response-more-points';
    trace.responseUpgrade = {original: fallback.cards, selected: preferred.cards,
      extraPoints: S.sum(preferred.cards) - S.sum(fallback.cards)};
  }
  if (checks) return checkAnswer(preferred);
  const reviewed = winning.win && rolloutReviews ? reviewScoringTrump(observation, preferred, ranked, trace, 1000 * thinkScale()) : preferred;
  const left = Math.min(2000 * thinkScale(), THINK_MS - (Date.now() - startedAt));
  if (exhausting && left < 600 * thinkScale() && trace) trace.exhaustingTrick = {skipped: 'budget', leftMs: left};
  const checked = exhausting && left >= 600 * thinkScale() ? reviewExhaustingResponse(observation, reviewed, ranked, trace, left, playoutPolicy(model)) : reviewed;
  return reviewLastDraw(checked, 1600 * thinkScale()); // 0.2.64 (T15) scaled; 0.2.40: 1600
}

// 0.2.42: the opponent's answer in the realistic last-draw evaluation — the Base model from his own cards, no reviews
// (the same continuation that predicted real stock-2 deals: 53.8 % predicted vs 55.6 % won on 252 leads).
function replyByModel(model, state) {
  const player = state.table ? 1 - state.table.player : state.leader;
  const legal = S.legalActions(state, player).filter(action => action.cards).map(action => ({...action, player: 0}));
  if (!legal.length) return null;
  const o = S.observation(state, player);
  const view = {...o, player: 0, leader: Number(state.leader !== player), scores: [state.scores[player], state.scores[1 - player]],
    playedByPlayer: [state.taken[player], state.taken[1 - player]], table: state.table ? {...state.table, player: 1} : null};
  return {...chooseAction(model, view, legal, undefined, {rolloutReviews: false, exactMaxMs: 0}), player};
}

function highestPlainCapture(best, trump) {
  const plain = best.filter(action => !action.cards.some(card => card.endsWith(trump)));
  if (plain.length < 2) return null;
  return plain.reduce((a, b) => S.sum(b.cards) > S.sum(a.cards) ? b : a);
}

// 0.2.41 (owner rule, match m8): when this trick empties the stock, winning it hands the open trump to the
// opponent and losing it gives the open trump to us. Compare the current answer with the cheapest way to lose the
// trick and with the cheapest win; the sampled play-out includes the draw, the open trump's value and the 61 threshold.
// 0.2.51 (decision audit 21.11.2026): these answers lost 1.5 ± 0.7 pp of deal-win chance each with only three candidates
// (the current answer, the cheapest loss, the cheapest win) scored by simple-player play-outs. Now every answer is scored
// on the same sampled worlds; the stock is empty right after this trick, so each play-out is the draw plus an exact end
// of the deal (a Trio completed by the draw ends it), and no model is involved unless a five-card hand needs scheduling.
function reviewExhaustingResponse(observation, current, ranked, trace, maxMs = 2000, policy = null) {
  const candidates = ranked.map(entry => entry.action);
  let index = candidates.indexOf(current);
  if (index < 0) index = candidates.findIndex(action => action.cards.length === current.cards.length && action.cards.every(card => current.cards.includes(card)));
  if (candidates.length < 2 || index < 0 || !policy) return current;
  const result = evaluateCandidates({...observation, value: {agreed: 1, lastProposer: null, pending: null}}, candidates, policy,
    {maxMs, minWorlds: 64, maxWorlds: 512 * T15_CAP, seedSalt: 0x5e5, stop: evidence => t15Stop(evidence, index)});
  if (result.status !== 'estimated') {
    if (trace) trace.exhaustingTrick = {status: result.status, reason: result.reason, openTrump: observation.openTrump, elapsedMs: result.elapsedMs};
    return current;
  }
  const pick = t15Choose(result, index);
  if (trace) trace.exhaustingTrick = {method: 'playouts', samples: result.worlds, actions: candidates.map(action => action.cards),
    scores: result.means.map(m => Math.round(m * 1000) / 1000), openTrump: observation.openTrump, best: candidates[pick.best].cards,
    gain: Math.round(pick.gain * 10000) / 10000, se: Math.round(pick.se * 10000) / 10000, changed: pick.changed, elapsedMs: result.elapsedMs};
  if (pick.changed && trace) trace.method = 'exhausting-trick-review';
  return candidates[pick.index];
}

module.exports = {Tracker, RoundResults, createOpponentHistory, readCards, summarize, completedCardScores, readPosition, position, proveOfferLoss, decideOfferFromSnapshot, decide, chooseAction,
  adviseRaise, chanceRaise, readOfferValue, offerButtonAction, chooseOfferResponse, readRefreshPosition, fallbackPosition, lowerEqualDiscard,
  createThinkerClient, playoutPolicy, setThinkBudget, getThinkBudget, setParallelScale, setLeadReviewOverride};
