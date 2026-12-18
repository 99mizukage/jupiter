'use strict';
const S = require('../outputs/trio-agent/simulator.cjs');
const format = 'trio-mlp-action-value-v1';
// Fixed public-information schema; suits remain explicit, scores are actor-relative.
function features(o, a) {
  const piles = o.playedByPlayer || [[], []];
  const groups = [o.hand, a.cards || [], o.table?.cards || [], piles[o.player],
    piles[1-o.player], o.openTrump ? [o.openTrump] : []];
  return [...groups.flatMap(cards => S.deck.map(c => Number(cards.includes(c)))),
    ...['S','H','D','C'].map(s => Number(s === o.trump)),
    o.scores[o.player]/120, o.scores[1-o.player]/120, o.stockCount/26,
    o.opponentCount/5, Number(o.phase === 'response'), Number(o.leader === o.player),
    Number(Boolean(o.table?.quintet)), (o.value?.agreed || 1)/6,
    ...['lead','play','beat','give','quintet','accept'].map(t => Number(a.type === t))];
}
function forward(model, x) {
  if(x.length !== model.input || !x.every(Number.isFinite)) throw Error('Invalid neural features');
  const activations = [x];
  for (let k=0;k<model.layers.length;k++) {
    const layer=model.layers[k], input=activations.at(-1);
    activations.push(layer.bias.map((b,j) => {
      let z=b; for(let i=0;i<input.length;i++) z+=input[i]*layer.weights[j][i];
      return k===model.layers.length-1 ? 1/(1+Math.exp(-Math.max(-30,Math.min(30,z)))) : Math.tanh(z);
    }));
  }
  return activations;
}
const predict=(model,x)=>forward(model,x).at(-1)[0];
// 0.2.51: features() built by direct indexing — the same array, element for element (checked by
// neural-policy-compile.test.cjs), without 216 includes() scans. Used by the compiled copy below.
const deckIndex = new Map(S.deck.map((card, i) => [card, i]));
function fastFeatures(o, a) {
  const piles = o.playedByPlayer || [[], []];
  const groups = [o.hand, a.cards || [], o.table?.cards || [], piles[o.player], piles[1-o.player], o.openTrump ? [o.openTrump] : []];
  const x = new Array(6 * 36 + 4 + 8 + 6).fill(0); // card masks, trump suit, 8 numbers, 6 action types = 234
  for (let g = 0; g < 6; g++) for (const card of groups[g]) {
    const i = deckIndex.get(card);
    if (i !== undefined) x[g * 36 + i] = 1;
  }
  let k = 216;
  for (const s of ['S','H','D','C']) x[k++] = Number(s === o.trump);
  x[k++] = o.scores[o.player]/120; x[k++] = o.scores[1-o.player]/120; x[k++] = o.stockCount/26;
  x[k++] = o.opponentCount/5; x[k++] = Number(o.phase === 'response'); x[k++] = Number(o.leader === o.player);
  x[k++] = Number(Boolean(o.table?.quintet)); x[k++] = (o.value?.agreed || 1)/6;
  for (const t of ['lead','play','beat','give','quintet','accept']) x[k++] = Number(a.type === t);
  return x;
}
// 0.2.51: a read-only compiled copy of a network for play-outs. predict() must return exactly what forward() returns, so
// every sum runs in the same order: the first layer adds only the non-zero inputs (most inputs are 0/1 card masks; a
// skipped 0*w term cannot change a sum), in increasing input order, and the other layers are dense. Weights are copied
// at compile time, so later in-place training of the source model does not reach the copy.
const compiledFormat = 'trio-mlp-action-value-v1-compiled';
// 0.2.64: the hidden layers run in WebAssembly SIMD when available (neural-wasm.cjs) — the same values bit for bit.
const {createWasmPredict} = require('./neural-wasm.cjs');
function compile(model, {wasm = true} = {}) {
  if (model.format !== format || !Array.isArray(model.layers) || !model.layers.length) throw Error('Not a neural action-value model');
  const layers = model.layers.map((layer, k) => {
    const outN = layer.bias.length, inN = layer.weights[0].length, w = new Float64Array(outN * inN);
    for (let j = 0; j < outN; j++) {
      const row = layer.weights[j];
      if (row.length !== inN) throw Error('Ragged neural weights');
      // First layer column-major (one block per input), the rest row-major.
      for (let i = 0; i < inN; i++) w[k === 0 ? i * outN + j : j * inN + i] = row[i];
    }
    const b = new Float64Array(outN);
    for (let j = 0; j < outN; j++) b[j] = layer.bias[j];
    return {outN, inN, w, b, z: new Float64Array(outN)};
  });
  const input = model.input;
  // Synchronous and not re-entrant: each layer reuses its own output buffer.
  function compiledPredict(x) {
    if (x.length !== input || !x.every(Number.isFinite)) throw Error('Invalid neural features');
    let a = x;
    for (let k = 0; k < layers.length; k++) {
      const {outN, inN, w, b, z} = layers[k], last = k === layers.length - 1;
      z.set(b);
      if (k === 0) {
        for (let i = 0; i < inN; i++) {
          const v = a[i];
          if (v === 0) continue;
          for (let j = 0, off = i * outN; j < outN; j++) z[j] += v * w[off + j];
        }
      } else {
        // Four output neurons per pass, each with its own accumulator in the same input order (breaks the add-latency
        // chain without changing any sum).
        let j = 0;
        for (; j + 3 < outN; j += 4) {
          let s0 = z[j], s1 = z[j + 1], s2 = z[j + 2], s3 = z[j + 3];
          const o0 = j * inN, o1 = o0 + inN, o2 = o1 + inN, o3 = o2 + inN;
          for (let i = 0; i < inN; i++) {
            const v = a[i];
            s0 += v * w[o0 + i]; s1 += v * w[o1 + i]; s2 += v * w[o2 + i]; s3 += v * w[o3 + i];
          }
          z[j] = s0; z[j + 1] = s1; z[j + 2] = s2; z[j + 3] = s3;
        }
        for (; j < outN; j++) {
          let s = z[j];
          for (let i = 0, off = j * inN; i < inN; i++) s += a[i] * w[off + i];
          z[j] = s;
        }
      }
      for (let j = 0; j < outN; j++) z[j] = last ? 1/(1+Math.exp(-Math.max(-30,Math.min(30,z[j])))) : Math.tanh(z[j]);
      a = z;
    }
    return a[0];
  }
  const fast = wasm ? createWasmPredict(layers, input) : null;
  return Object.freeze({format: compiledFormat, input, featureSchema: model.featureSchema, predict: fast || compiledPredict,
    backend: fast ? 'wasm' : 'js'});
}
function train(rows,{hidden=[128,64],epochs=12,rate=.01,seed=918271}={}) {
  if(!rows.length || rows.some(r=>r.x.length!==rows[0].x.length || !r.x.every(Number.isFinite) || !(r.y>=0&&r.y<=1))) throw Error('Invalid training rows');
  const rng=S.random(seed), sizes=[rows[0].x.length,...hidden,1];
  const model={format,featureSchema:'public-card-masks-v1',input:sizes[0],hidden,epochs,rate,layers:[]};
  for(let k=1;k<sizes.length;k++) model.layers.push({bias:Array(sizes[k]).fill(0),
    weights:Array.from({length:sizes[k]},()=>Array.from({length:sizes[k-1]},()=>(rng()*2-1)*Math.sqrt(6/(sizes[k]+sizes[k-1]))))});
  const order=rows.slice();
  for(let e=0;e<epochs;e++) {
    for(let i=order.length-1;i>0;i--){const j=Math.floor(rng()*(i+1));[order[i],order[j]]=[order[j],order[i]];}
    for(const {x,y} of order) {
      const acts=forward(model,x); let delta=[acts.at(-1)[0]-y];
      for(let k=model.layers.length-1;k>=0;k--) {
        const layer=model.layers[k], input=acts[k], prev=Array(input.length).fill(0);
        for(let j=0;j<delta.length;j++) for(let i=0;i<input.length;i++) prev[i]+=layer.weights[j][i]*delta[j];
        for(let j=0;j<delta.length;j++) {
          layer.bias[j]-=rate*delta[j];
          for(let i=0;i<input.length;i++) layer.weights[j][i]-=rate*(delta[j]*input[i]+.00001*layer.weights[j][i]);
        }
        delta=prev.map((v,i)=>v*(1-input[i]*input[i]));
      }
    }
  }
  return model;
}
module.exports={format,compiledFormat,features,fastFeatures,predict,compile,train};
