'use strict';
// Scores move choices on the hard positions against the reference (study/hardset.cjs). For a chosen move c in position i:
// loss = ref(best) - ref(c) (share of deals won), clear error = loss > 2 SE of the paired difference. Means come with 95 %
// intervals from a bootstrap over matches (positions of one match are related): 10 000 resamples, seed 20261209.
//   node study/hardset-score.cjs <positions.json> <reference.jsonl> [choices.jsonl] [base-choices.jsonl]
// Without choices: the moves that were played. With two choice files: their paired difference (first minus base).
const fs = require('fs');
const [posFile, refFile, choiceFile, baseFile] = process.argv.slice(2);
const positions = JSON.parse(fs.readFileSync(posFile, 'utf8'));
const rows = l => fs.readFileSync(l, 'utf8').trim().split('\n').map(x => JSON.parse(x));
const ref = new Map(rows(refFile).filter(r => r.status === 'estimated').map(r => [r.id, r]));
const choicesOf = f => f ? new Map(rows(f).map(r => [r.id, r.choice])) : new Map(positions.map(p => [p.id, p.played]));
const patch = v => v ? Number(String(v).split('.')[2]) : NaN;
const versionGroup = v => { const n = patch(v); return !Number.isFinite(n) ? 'unknown' : n <= 38 ? '0.2.38' : n <= 45 ? '0.2.39-45'
  : n <= 57 ? '0.2.46-57' : n <= 63 ? '0.2.58-63' : n <= 67 ? '0.2.64-67' : '0.2.68+'; };
const stockGroup = s => s > 12 ? '13+' : s > 6 ? '7-12' : '1-6';

function score(choices) {
  const out = [];
  for (const p of positions) {
    const r = ref.get(p.id), c = choices.get(p.id);
    if (!r || !Number.isInteger(c) || c < 0 || c >= r.means.length) continue;
    const loss = r.means[r.best] - r.means[c], second = Math.max(...r.means.filter((_, i) => i !== r.best));
    const secondIndex = r.means.indexOf(second);
    out.push({p, match: p.id.split(':')[0], loss, clear: loss > 2 * r.se[c], same: c === r.best,
      decisive: r.means[r.best] - second > 2 * r.se[secondIndex]});
  }
  return out;
}

function rng(seed) { let a = seed >>> 0; return () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1);
  t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }

// Mean of value(x) over items, 95 % interval by resampling matches.
function summarize(items, value) {
  if (!items.length) return null;
  const byMatch = new Map();
  for (const x of items) { const m = byMatch.get(x.match) || [0, 0]; m[0] += value(x); m[1]++; byMatch.set(x.match, m); }
  const ms = [...byMatch.values()], total = ms.reduce((s, m) => s + m[0], 0) / items.length, R = rng(20261209), boot = [];
  for (let b = 0; b < 10000; b++) {
    let s = 0, n = 0;
    for (let i = 0; i < ms.length; i++) { const m = ms[Math.floor(R() * ms.length)]; s += m[0]; n += m[1]; }
    boot.push(s / n);
  }
  boot.sort((a, b) => a - b);
  return {n: items.length, matches: ms.length, mean: total, lo: boot[249], hi: boot[9749]};
}
const pct = s => s && {n: s.n, matches: s.matches, mean: +(100 * s.mean).toFixed(3), lo: +(100 * s.lo).toFixed(3), hi: +(100 * s.hi).toFixed(3)};

function report(items) {
  const block = xs => ({lossPp: pct(summarize(xs, x => x.loss)), clearErrorsPct: pct(summarize(xs, x => +x.clear)), sameAsBestPct: pct(summarize(xs, x => +x.same))});
  const groups = (f, xs) => { const g = {}; for (const x of xs) (g[f(x)] ||= []).push(x); return Object.fromEntries(Object.entries(g).sort().map(([k, v]) => [k, block(v)])); };
  const part = xs => ({all: block(xs), byVersion: groups(x => versionGroup(x.p.version), xs), byPhase: groups(x => x.p.phase, xs),
    byMethod: groups(x => x.p.method ?? 'none', xs), byStock: groups(x => stockGroup(x.p.stock), xs)});
  return {all: part(items), decisive: part(items.filter(x => x.decisive))};
}

const a = score(choicesOf(choiceFile));
if (!baseFile) console.log(JSON.stringify({scored: a.length, reference: ref.size, positions: positions.length, ...report(a)}, null, 1));
else {
  const b = new Map(score(choicesOf(baseFile)).map(x => [x.p.id, x])), paired = a.filter(x => b.has(x.p.id)).map(x => ({...x, diff: x.loss - b.get(x.p.id).loss}));
  console.log(JSON.stringify({paired: paired.length, lossDifferencePp: pct(summarize(paired, x => x.diff)),
    decisive: pct(summarize(paired.filter(x => x.decisive), x => x.diff))}, null, 1));
}
