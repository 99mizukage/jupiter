'use strict';
// Point 5a (19.12.2026): the Harbor network move of the play-outs, faster. All options of one move share one position, so the
// first layer adds the position's inputs once (bias + every non-action input) and each option adds only its own inputs: its cards
// (inputs 36-71) and its type (228-233). tanh comes from a cubic Hermite table on a 1/256 step (|error| < 1e-11). The sums of the
// first layer run in another order than in neural-policy.cjs, so values differ from compiledPredict by about 1e-12; on 6 831
// play-out moves the chosen option never changed (smallest gap between the two best options there: 5.7e-8).
// Same WebAssembly kernels as neural-wasm.cjs (f64 SIMD). compileFast returns null where WebAssembly is unavailable.
const {moduleBytes} = require('./neural-wasm.cjs');
const {deck} = require('../outputs/trio-agent/simulator.cjs');

const STEP = 256, MAX = 20, SIZE = MAX * STEP + 2, TV = new Float64Array(SIZE), TD = new Float64Array(SIZE);
for (let i = 0; i < SIZE; i++) { const t = Math.tanh(i / STEP); TV[i] = t; TD[i] = (1 - t * t) / STEP; }
function tanhT(x) {
  const ax = x < 0 ? -x : x;
  if (ax >= MAX) return x < 0 ? -1 : 1;
  const u = ax * STEP, i = u | 0, f = u - i, f2 = f * f, f3 = f2 * f;
  const y = (2 * f3 - 3 * f2 + 1) * TV[i] + (f3 - 2 * f2 + f) * TD[i] + (3 * f2 - 2 * f3) * TV[i + 1] + (f3 - f2) * TD[i + 1];
  return x < 0 ? -y : y;
}

const INPUT = 234, CARDS = 36, TYPE = 228, TYPES = ['lead', 'play', 'beat', 'give', 'quintet', 'accept'];
const deckIndex = new Map(deck.map((card, i) => [card, i]));

function compileFast(model) {
  try {
    if (typeof WebAssembly !== 'object' || model.input !== INPUT || model.layers.length !== 3) return null;
    const [L0, L1, L2] = model.layers, n0 = L0.bias.length, n1 = L1.bias.length;
    if (n0 % 2 || n1 % 8 || L0.weights[0].length !== INPUT || L1.weights[0].length !== n0 || L2.weights[0].length !== n1) return null;
    const align = n => Math.ceil(n / 16) * 16;
    let top = 0;
    const take = bytes => { const at = top; top = align(top + bytes); return at; };
    const xP = take(INPUT * 8), w0 = take(INPUT * n0 * 8), baseP = take(n0 * 8), z0 = take(n0 * 8), w1 = take(n0 * n1 * 8), z1 = take(n1 * 8);
    const {dense, sparse, memory} = new WebAssembly.Instance(new WebAssembly.Module(moduleBytes(Math.ceil(top / 65536) + 1)), {}).exports;
    const f64 = new Float64Array(memory.buffer);
    for (let i = 0, at = w0 / 8; i < INPUT; i++) for (let j = 0; j < n0; j++) f64[at++] = L0.weights[j][i]; // column-major
    for (let b = 0, at = w1 / 8; b < n1 / 8; b++) for (let i = 0; i < n0; i++) for (let q = 0; q < 4; q++) for (let lane = 0; lane < 2; lane++)
      f64[at++] = L1.weights[8 * b + 2 * q + lane][i];
    const view = (p, n) => f64.subarray(p / 8, p / 8 + n);
    const x = view(xP, INPUT), base = view(baseP, n0), Z0 = view(z0, n0), Z1 = view(z1, n1);
    const b0 = Float64Array.from(L0.bias), b1 = Float64Array.from(L1.bias), w2 = Float64Array.from(L2.weights[0]), b2 = L2.bias[0];
    // values(o, actions): the network's value of every action in the actor's view o (the fields fastFeatures reads).
    function values(o, actions) {
      x.fill(0);
      const piles = o.playedByPlayer || [[], []], groups = [o.hand, null, o.table?.cards || [], piles[o.player], piles[1 - o.player], o.openTrump ? [o.openTrump] : []];
      for (let g = 0; g < 6; g++) if (g !== 1) for (const card of groups[g]) { const i = deckIndex.get(card); if (i !== undefined) x[g * CARDS + i] = 1; }
      let k = 216;
      for (const s of ['S', 'H', 'D', 'C']) x[k++] = Number(s === o.trump);
      x[k++] = o.scores[o.player] / 120; x[k++] = o.scores[1 - o.player] / 120; x[k++] = o.stockCount / 26; x[k++] = o.opponentCount / 5;
      x[k++] = Number(o.phase === 'response'); x[k++] = Number(o.leader === o.player); x[k++] = Number(Boolean(o.table?.quintet)); x[k++] = (o.value?.agreed || 1) / 6;
      if (!x.every(Number.isFinite)) throw Error('Invalid neural features');
      base.set(b0); sparse(xP, w0, baseP, INPUT, n0 / 2); // action inputs are 0 here
      const out = new Float64Array(actions.length);
      for (let a = 0; a < actions.length; a++) {
        const {cards = [], type} = actions[a], t = TYPES.indexOf(type);
        for (const card of cards) { const i = deckIndex.get(card); if (i !== undefined) x[CARDS + i] = 1; }
        if (t >= 0) x[TYPE + t] = 1;
        Z0.set(base);
        sparse(xP + CARDS * 8, w0 + CARDS * n0 * 8, z0, CARDS, n0 / 2);
        sparse(xP + TYPE * 8, w0 + TYPE * n0 * 8, z0, TYPES.length, n0 / 2);
        for (let j = 0; j < n0; j++) Z0[j] = tanhT(Z0[j]);
        Z1.set(b1); dense(z0, w1, z1, n0, n1 / 8);
        let s = b2;
        for (let j = 0; j < n1; j++) s += tanhT(Z1[j]) * w2[j];
        out[a] = 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, s))));
        for (const card of cards) { const i = deckIndex.get(card); if (i !== undefined) x[CARDS + i] = 0; }
        if (t >= 0) x[TYPE + t] = 0;
      }
      return out;
    }
    return Object.freeze({values, backend: 'wasm-batch'});
  } catch {
    return null;
  }
}

module.exports = {compileFast, tanhT};
