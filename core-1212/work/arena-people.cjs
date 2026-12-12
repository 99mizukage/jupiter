'use strict';
// 0.2.74 candidate (Trio-People-2026-12-11): the opponent inside the play-outs moves like people, not like the helm.
// The model of people (step 1 of PROTOCOL.md, fitted 11.12.2026 on the opponents' moves of 2 400 earlier deals and checked on
// 159 later matches: +0.18 nats per move over the noisy network): P(move) ∝ exp(β·logit(q) + w·g), q = the shipped network's
// value of the move from the opponent's side, g = plain features of the move. A move is drawn by these probabilities with a
// random number taken from the position, so the same position gets the same move on every candidate of one check.
// Our own side in the play-outs keeps the helm's play-out policy.
const S = require('../outputs/trio-agent/simulator.cjs');
const N = require('./neural-policy.cjs');
const {resolveResponse} = require('../outputs/trio-agent/response.cjs');
const {playoutView} = require('./arena-playout.cjs');

const MODEL = Object.freeze({"format":"people-softmax-v1","beta":[[1.95858,1.16139,0.49346],[2.06577,1.49697,0.56536]],"w":[[4.63063,0.5377,-1.14642,-1.98233,0.34879,0.76663,-0.79262,-1.71036],[1.00421,-4.02466,0.76236,-2.34593,1.58744,0.68582,-0.23841,0.08893]]});
const bucket = stock => stock >= 12 ? 0 : stock > 0 ? 1 : 2;
const logit = q => { const p = Math.min(1 - 1e-3, Math.max(1e-3, q)); return Math.log(p / (1 - p)); };

function styleOf(state, player, action) {
  const t = state.trump, hand = state.hands[player], cards = action.cards, early = state.stock.length >= 12 ? 1 : 0;
  const pts = cards.reduce((s, c) => s + S.points(c), 0), trumps = cards.filter(c => c.endsWith(t)).length;
  const left = hand.filter(c => !cards.includes(c) && c.endsWith(t)).length;
  if (!state.table) {
    const highPlain = cards.filter(c => !c.endsWith(t) && S.points(c) >= 10).length;
    return [cards.length / 3, pts / 21, trumps / 2, highPlain / 2, cards.every(c => S.points(c) === 0) ? 1 : 0, left / 3, early * pts / 21, early * trumps / 2];
  }
  const lead = state.table.cards, r = resolveResponse({lead, response: cards, trump: t, site: state.site, action: 'play'});
  const takes = r.winner === 'leader' ? 0 : 1, leadPts = lead.reduce((s, c) => s + S.points(c), 0);
  const late = state.stock.length > 0 && state.stock.length < 12 ? 1 : 0;
  return [takes, takes ? 0 : pts / 21, takes ? (pts + leadPts) / 21 : 0, trumps / 2, left / 3, takes * early, takes * late, early * trumps / 2];
}

function people(model, pilot) {
  const net = model?.format === N.format ? N.compile(model) : model;
  return (state, player) => {
    const legal = S.legalActions(state, player).filter(a => a.cards);
    if (legal.length < 2 || legal.some(a => !['lead', 'play'].includes(a.type))) return pilot(state, player);
    const view = playoutView(state, player), ph = state.table ? 1 : 0, b = MODEL.beta[ph][bucket(state.stock.length)], w = MODEL.w[ph];
    const sc = legal.map(a => b * logit(net.predict(N.fastFeatures(view, {...a, player: 0}))) + styleOf(state, player, a).reduce((s, x, k) => s + w[k] * x, 0));
    const mx = Math.max(...sc), e = sc.map(x => Math.exp(x - mx)), sum = e.reduce((x, y) => x + y, 0);
    let h = 2166136261;
    const key = JSON.stringify([state.hands, state.table?.cards ?? null, state.scores, state.stock.length]);
    for (let i = 0; i < key.length; i++) h = Math.imul(h ^ key.charCodeAt(i), 16777619) >>> 0;
    let u = h / 4294967296 * sum, i = 0;
    while (i < e.length - 1 && u >= e[i]) { u -= e[i]; i++; }
    return {...legal[i], player: 0};
  };
}
// The play-out policy of a check where `me` is our seat: our side as the helm, the other side as people.
const twoSided = (pilot, person, me) => (state, player) => player === me ? pilot(state, player) : person(state, player);

module.exports = {MODEL, styleOf, people, twoSided};
