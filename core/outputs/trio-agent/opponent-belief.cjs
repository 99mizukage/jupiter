'use strict';

const {cover} = require('./quintet.cjs');
const S = require('./simulator.cjs');

// A witnessed response and a complete captured-card delta establish which
// cards were played. A failed cover is soft evidence because yielding is legal.
function createOpponentHistory() {
  let round, pending, recent;
  return {
    observe(key, cards, trump) {
      if (key !== round) { round = key; pending = recent = null; }
      if (!cards.valid || !/^[SHDC]$/.test(trump)) return null;
      const played = cards.taken.flat();
      if (recent && played.length !== recent.capturedCount) recent = null;
      if (pending && played.length > pending.played.size) {
        const delta = played.filter(card => !pending.played.has(card));
        const reply = delta.filter(card => !pending.lead.includes(card));
        const draws = (pending.stock - cards.stock) / 2;
        if (delta.length === 2 * pending.lead.length && reply.length === pending.lead.length &&
            pending.lead.every(card => delta.includes(card)) && [0, 1].includes(draws) &&
            cards.taken[0].includes(pending.lead[0]) && !cover(pending.lead, reply, trump)) {
          recent = {lead: pending.lead, reply, draws, capturedCount: played.length};
        }
        pending = null;
      }
      if (cards.table.length > 0 && cards.table.length < 5 && cards.table.every(card => card.owner === 'player')) {
        const lead = cards.table.map(card => card.code);
        if (lead.every(card => card.endsWith(lead[0].slice(-1)))) pending = {lead, played: new Set(played), stock: cards.stock};
      }
      return recent;
    }
  };
}

function canCover(lead, hand, trump) {
  for (let mask = 1; mask < 1 << hand.length; mask++) {
    const reply = hand.filter((_, i) => mask & (1 << i));
    if (reply.length === lead.length && cover(lead, reply, trump)) return true;
  }
  return false;
}

function evidenceWeight(o, hand) {
  const evidence = o.opponentEvidence;
  if (!evidence || evidence.capturedCount !== o.played.length) return 1;
  const remaining = [...hand, ...(o.table?.player === 1 - o.player ? o.table.cards : [])];
  const priorHands = evidence.draws ? remaining.map((_, i) => remaining.filter((_, j) => i !== j)) : [remaining];
  if (!priorHands.length) return 1;
  // Average over the possible new card. A modelled deliberate surrender
  // remains possible even when every previous hand could have beaten.
  return priorHands.reduce((sum, prior) => sum + (canCover(evidence.lead, [...prior, ...evidence.reply], o.trump) ? 0.55 : 1), 0) / priorHands.length;
}

function summarizeBelief(o, action, sampleWorld, rng, limit = 96) {
  const cards = {}, trumps = [0, 0, 0, 0, 0, 0];
  let coverCount = 0, next61 = 0;
  const deadline = Date.now() + 65;
  let samples = 0;
  for (; samples < limit && Date.now() < deadline; samples++) {
    const world = sampleWorld(o, rng);
    const hand = world.hands[1 - o.player];
    for (const card of hand) cards[card] = (cards[card] ?? 0) + 1;
    trumps[hand.filter(card => card.endsWith(o.trump)).length]++;
    if (action.type === 'lead') {
      let beats = false, reaches = false;
      for (let mask = 1; mask < 1 << hand.length; mask++) {
        const reply = hand.filter((_, i) => mask & (1 << i));
        if (reply.length !== action.cards.length || !cover(action.cards, reply, o.trump)) continue;
        beats = true;
        if (o.scores[1 - o.player] + S.sum([...action.cards, ...reply]) >= 61) reaches = true;
      }
      coverCount += Number(beats);
      next61 += Number(reaches);
    } else if (action.type === 'play' && o.table) {
      next61 += Number(!cover(o.table.cards, action.cards, o.trump) &&
        o.scores[1 - o.player] + S.sum([...o.table.cards, ...action.cards]) >= 61);
    }
  }
  if (samples < 16) return null;
  const unknown = S.deck.filter(card => ![...o.hand, ...o.played, ...(o.table?.cards ?? []), o.openTrump].includes(card));
  return {samples, evidence: o.opponentEvidence ?? null,
    cards: Object.fromEntries(unknown.map(card => [card, (cards[card] ?? 0) / samples])),
    trumpCount: trumps.map(count => count / samples),
    canCoverLead: action.type === 'lead' ? coverCount / samples : null,
    canReach61ThisTrick: o.scores[1 - o.player] >= 61 ? null : next61 / samples};
}

module.exports = {createOpponentHistory, evidenceWeight, summarizeBelief};
