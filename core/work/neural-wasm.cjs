'use strict';
// 0.2.64: WebAssembly (SIMD) kernels for the compiled network of neural-policy.cjs. Exactly the same sums as compiledPredict:
// every output starts from its bias and adds its input terms one by one in increasing input order, each term rounded as
// v * w and then added (no fused multiply-add); two outputs share one f64x2 lane pair, so nothing is reordered. The
// activations (Math.tanh, the logistic of the last layer) stay in JavaScript. Hand-encoded module (no tool chain), weights
// live in its memory. createWasmPredict returns null where WebAssembly or SIMD is unavailable (the caller keeps JavaScript).

// --- minimal encoder -------------------------------------------------------------------------------------------------
const uleb = n => { const out = []; do { let b = n & 0x7f; n >>>= 7; if (n) b |= 0x80; out.push(b); } while (n); return out; };
const sleb = n => { const out = []; for (;;) { let b = n & 0x7f; n >>= 7; const done = (n === 0 && !(b & 0x40)) || (n === -1 && (b & 0x40)); if (!done) b |= 0x80; out.push(b); if (done) return out; } };
const vec = items => [...uleb(items.length), ...items.flat()];
const section = (id, bytes) => [id, ...uleb(bytes.length), ...bytes];
const I32 = 0x7f, V128 = 0x7b;
const op = {
  block: [0x02, 0x40], loop: [0x03, 0x40], if: [0x04, 0x40], end: [0x0b], brIf: d => [0x0d, ...uleb(d)],
  get: i => [0x20, ...uleb(i)], set: i => [0x21, ...uleb(i)], tee: i => [0x22, ...uleb(i)],
  i32: n => [0x41, ...sleb(n)], add: [0x6a], mul: [0x6c], ltU: [0x49],
  f64Load: [0x2b, 3, 0], f64Ne: [0x62], f64Const0: [0x44, 0, 0, 0, 0, 0, 0, 0, 0],
  vLoad: off => [0xfd, 0x00, 4, ...uleb(off)], vStore: off => [0xfd, 0x0b, 4, ...uleb(off)],
  splat: [0xfd, 0x14], fadd: [0xfd, 0xf0, 0x01], fmul: [0xfd, 0xf2, 0x01],
};

// dense(a, w, z, inN, blocks): z[8b..8b+7] += sum_i a[i] * W; weights per (block b, input i): 4 lane pairs, 64 bytes.
// params 0 a, 1 w, 2 z, 3 inN, 4 blocks; locals 5 b, 6 i, 7 ap, 8..11 acc0..3 (v128), 12 av (v128).
const dense = (() => {
  const acc = p => 8 + p;
  const body = [
    ...op.i32(0), ...op.set(5),
    ...op.block, ...op.loop,
    ...[0, 1, 2, 3].flatMap(p => [...op.get(2), ...op.vLoad(16 * p), ...op.set(acc(p))]),
    ...op.get(0), ...op.set(7), ...op.i32(0), ...op.set(6),
    ...op.loop,
    ...op.get(7), ...op.f64Load, ...op.splat, ...op.set(12),
    ...[0, 1, 2, 3].flatMap(p => [...op.get(acc(p)), ...op.get(12), ...op.get(1), ...op.vLoad(16 * p), ...op.fmul, ...op.fadd, ...op.set(acc(p))]),
    ...op.get(1), ...op.i32(64), ...op.add, ...op.set(1),
    ...op.get(7), ...op.i32(8), ...op.add, ...op.set(7),
    ...op.get(6), ...op.i32(1), ...op.add, ...op.tee(6), ...op.get(3), ...op.ltU, ...op.brIf(0),
    ...op.end,
    ...[0, 1, 2, 3].flatMap(p => [...op.get(2), ...op.get(acc(p)), ...op.vStore(16 * p)]),
    ...op.get(2), ...op.i32(64), ...op.add, ...op.set(2),
    ...op.get(5), ...op.i32(1), ...op.add, ...op.tee(5), ...op.get(4), ...op.ltU, ...op.brIf(0),
    ...op.end, ...op.end,
    ...op.end,
  ];
  return [...vec([[3, I32], [4, V128], [1, V128]].map(([n, t]) => [...uleb(n), t])), ...body];
})();

// sparse(x, w, z, inN, pairs): for every input i with x[i] != 0, in increasing i: z[j] += x[i] * w[i * outN + j] for all j
// (column-major weights, two outputs per lane pair). params 0 x, 1 w, 2 z, 3 inN, 4 pairs; locals 5 i, 6 j, 7 zp, 8 wp, 9 av.
const sparse = (() => {
  const body = [
    ...op.i32(0), ...op.set(5),
    ...op.block, ...op.loop,
    ...op.get(0), ...op.f64Load, ...op.f64Const0, ...op.f64Ne,
    ...op.if,
    ...op.get(0), ...op.f64Load, ...op.splat, ...op.set(9),
    ...op.get(2), ...op.set(7), ...op.get(1), ...op.set(8), ...op.i32(0), ...op.set(6),
    ...op.loop,
    ...op.get(7), ...op.get(7), ...op.vLoad(0), ...op.get(9), ...op.get(8), ...op.vLoad(0), ...op.fmul, ...op.fadd, ...op.vStore(0),
    ...op.get(7), ...op.i32(16), ...op.add, ...op.set(7),
    ...op.get(8), ...op.i32(16), ...op.add, ...op.set(8),
    ...op.get(6), ...op.i32(1), ...op.add, ...op.tee(6), ...op.get(4), ...op.ltU, ...op.brIf(0),
    ...op.end,
    ...op.end,
    // next input: x += 8, w += pairs * 16 (one column)
    ...op.get(0), ...op.i32(8), ...op.add, ...op.set(0),
    ...op.get(1), ...op.get(4), ...op.i32(16), ...op.mul, ...op.add, ...op.set(1),
    ...op.get(5), ...op.i32(1), ...op.add, ...op.tee(5), ...op.get(3), ...op.ltU, ...op.brIf(0),
    ...op.end, ...op.end,
    ...op.end,
  ];
  return [...vec([[4, I32], [1, V128]].map(([n, t]) => [...uleb(n), t])), ...body];
})();

function moduleBytes(pages) {
  const type = [0x60, ...vec([I32, I32, I32, I32, I32].map(t => [t])), 0x00];
  const name = s => [...uleb(s.length), ...Array.from(s, c => c.charCodeAt(0))];
  return Uint8Array.from([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    ...section(1, vec([type])),
    ...section(3, vec([[0], [0]])),
    ...section(5, vec([[0x00, ...uleb(pages)]])),
    ...section(7, vec([[...name('dense'), 0x00, 0], [...name('sparse'), 0x00, 1], [...name('memory'), 0x02, 0]])),
    ...section(10, vec([[...uleb(dense.length), ...dense], [...uleb(sparse.length), ...sparse]])),
  ]);
}

// The compiled layers of neural-policy.cjs compile(): layer 0 column-major (w[i * outN + j]), the others row-major.
// Returns predict(x) or null (WebAssembly/SIMD unavailable, or a layer shape the kernels do not cover).
function createWasmPredict(layers, input) {
  try {
    if (typeof WebAssembly !== 'object' || layers.length < 2) return null;
    if (layers[0].outN % 2 !== 0) return null;
    for (let k = 1; k < layers.length - 1; k++) if (layers[k].outN % 8 !== 0) return null;
    const align = n => Math.ceil(n / 16) * 16;
    let top = 0;
    const take = bytes => { const at = top; top = align(top + bytes); return at; };
    const xPtr = take(input * 8);
    const plan = layers.map((layer, k) => ({k, outN: layer.outN, inN: layer.inN, last: k === layers.length - 1,
      wasm: k < layers.length - 1, w: k < layers.length - 1 ? take(layer.w.length * 8) : -1, z: take(layer.outN * 8), b: layer.b, wJs: layer.w}));
    const bytes = moduleBytes(Math.ceil(top / 65536) + 1);
    if (!WebAssembly.validate(bytes)) return null;
    const instance = new WebAssembly.Instance(new WebAssembly.Module(bytes), {});
    const {dense: denseFn, sparse: sparseFn, memory} = instance.exports;
    const f64 = new Float64Array(memory.buffer);
    for (const p of plan) {
      if (!p.wasm) continue;
      const W = f64.subarray(p.w / 8, p.w / 8 + p.wJs.length);
      if (p.k === 0) W.set(p.wJs); // already column-major
      else {
        // row-major w[j * inN + i] -> per block of 8 outputs, per input, 4 lane pairs (outputs 8b+2q, 8b+2q+1)
        let at = 0;
        for (let b = 0; b < p.outN / 8; b++) for (let i = 0; i < p.inN; i++) for (let q = 0; q < 4; q++)
          for (let lane = 0; lane < 2; lane++) W[at++] = p.wJs[(8 * b + 2 * q + lane) * p.inN + i];
      }
      p.zView = f64.subarray(p.z / 8, p.z / 8 + p.outN);
    }
    const xView = f64.subarray(xPtr / 8, xPtr / 8 + input);
    const tail = plan[plan.length - 1];
    return function wasmPredict(x) {
      if (x.length !== input || !x.every(Number.isFinite)) throw Error('Invalid neural features');
      xView.set(x);
      let aPtr = xPtr, a = xView;
      for (const p of plan) {
        if (p.wasm) {
          const z = p.zView;
          z.set(p.b);
          if (p.k === 0) sparseFn(aPtr, p.w, p.z, p.inN, p.outN / 2);
          else denseFn(aPtr, p.w, p.z, p.inN, p.outN / 8);
          for (let j = 0; j < p.outN; j++) z[j] = Math.tanh(z[j]);
          aPtr = p.z; a = z;
        } else {
          // last layer in JavaScript, as compiledPredict: bias, then the terms in input order
          // only the first output is returned (the action value), as compiledPredict returns a[0]
          let s = p.b[0];
          for (let i = 0; i < p.inN; i++) s += a[i] * p.wJs[i];
          return 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, s))));
        }
      }
      return a[0];
    };
  } catch {
    return null;
  }
}

module.exports = {createWasmPredict, moduleBytes};
