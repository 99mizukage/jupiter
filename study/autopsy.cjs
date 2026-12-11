'use strict';
// Open-card autopsy of played-out deals (idea 4 of 11.12.2026). For each of our decisions with cards in the stock and 2+
// ordinary legal moves, every legal move is played out on W hindsight worlds (study/deals.cjs: the opponent's hand and the
// stock order drawn among the arrangements consistent with everything that happened later in the deal). The two sides continue
// with the play-out policy of the pilot (or the opponent with a model of people, --human). The mean is the move's value given
// what the cards really were, as far as the record tells.
//   node study/autopsy.cjs run data/matches.json out/autopsy.jsonl --worlds 64 [--shard 0 --of 1 --threads 4 --human m.json --salt n]
// Rows: one per position; logs print counts and timings only.
const fs = require('fs'), path = require('path');
const {Worker, isMainThread, workerData, parentPort} = require('worker_threads');
const CORE = path.join(__dirname, '..', 'core');
const S = require(path.join(CORE, 'outputs/trio-agent/simulator.cjs'));
const {classifyHand} = require(path.join(CORE, 'outputs/trio-agent/combinations.cjs'));
const D = require('./deals.cjs');

const same = (a, b) => a.length === b.length && a.every(c => b.includes(c));
function legalOf(o) {
  if (classifyHand(o.hand, o.trump)) return [];
  return S.legalActions({...o, hands: [o.hand, Array(o.opponentCount)], value: {agreed: 6}}, 0).filter(a => ['lead', 'play'].includes(a.type));
}
const hash = s => { let n = 2166136261; for (let i = 0; i < s.length; i++) n = Math.imul(n ^ s.charCodeAt(i), 16777619) >>> 0; return n; };

// All usable deals of the records, in a fixed order: a deal is kept only when a hindsight world exists at every decision.
function usableDeals(records) {
  const out = [], counts = {deals: 0, dropped: 0, skipped: {}};
  for (const r of records) {
    const {deals, skipped} = D.deals(r);
    for (const [k, v] of Object.entries(skipped)) counts.skipped[k] = (counts.skipped[k] || 0) + v;
    for (const d of deals) {
      counts.deals++;
      const rng = S.random(hash(`${d.record}:${d.round}:check`));
      if (d.steps.every((_, k) => D.hindsightWorld(d, k, rng))) out.push(d); else counts.dropped++;
    }
  }
  return {deals: out, counts};
}

function positionsOf(d) {
  const out = [];
  d.steps.forEach((s, k) => {
    const o = s.o;
    if (!(o.stockCount > 0)) return;
    const legal = legalOf(o);
    if (legal.length < 2) return;
    const played = legal.findIndex(a => same(a.cards, s.cards));
    if (played < 0) return;
    const live = s.decision?.winChance?.chance ?? null;
    out.push({id: `${d.record}:${s.index}`, deal: `${d.record}:${d.round}`, k, phase: o.phase, stock: o.stockCount, legal, played,
      method: s.method, result: d.result, live});
  });
  return out;
}

function evaluate(d, p, policy, worlds, salt) {
  const rng = S.random(hash(p.id) ^ salt), me = d.me, sums = p.legal.map(() => 0), margins = p.legal.map(() => 0), perWorld = [];
  let n = 0, failed = 0;
  while (n < worlds && failed < worlds) {
    const w = D.hindsightWorld(d, p.k, rng);
    if (!w) { failed++; continue; }
    const vals = [];
    let ok = true;
    for (let i = 0; i < p.legal.length; i++) {
      const r = playout(policy, w, {...p.legal[i], player: me}, me);
      if (!r) { ok = false; break; }
      vals.push(r.win); margins[i] += r.margin;
    }
    if (!ok) { failed++; continue; }
    vals.forEach((v, i) => { sums[i] += v; });
    perWorld.push(vals);
    n++;
  }
  if (!n) return {id: p.id, status: 'failed'};
  const means = sums.map(s => s / n), best = means.indexOf(Math.max(...means));
  const se = p.legal.map((_, i) => { const dd = perWorld.map(v => v[best] - v[i]), m = dd.reduce((a, b) => a + b, 0) / n;
    return n > 1 ? Math.sqrt(dd.reduce((a, b) => a + (b - m) ** 2, 0) / (n * (n - 1))) : null; });
  return {...p, legal: p.legal.map(a => a.cards), status: 'estimated', worlds: n, means: means.map(x => +x.toFixed(4)),
    pointMeans: margins.map(x => +(x / n).toFixed(2)), best, se: se.map(x => x == null ? null : +x.toFixed(4))};
}

let P = null;
function playout(policy, world, action, me) {
  P ??= require(path.join(CORE, 'work/arena-playout.cjs'));
  return P.playout(P.playoutStep(world, action), me, policy);
}

function arg(name, fallback) { const i = process.argv.indexOf('--' + name); return i > 0 ? process.argv[i + 1] : fallback; }

if (!isMainThread && workerData?.role === 'autopsy') {
  const {dealsJson, worlds, salt, humanModel} = workerData;
  const B = require(path.join(CORE, 'work/arena-browser.cjs'));
  const pilot = B.playoutPolicy(JSON.parse(fs.readFileSync(path.join(CORE, 'outputs/arena-qnet/qnet.folded.json'), 'utf8')));
  let policy = pilot;
  if (humanModel) { const H = require('./human.cjs'), human = H.policy(humanModel, pilot); policy = (s, player) => player === 0 ? pilot(s, player) : human(s, player); }
  for (const d of JSON.parse(dealsJson)) for (const p of positionsOf(d)) parentPort.postMessage(evaluate(d, p, policy, worlds, salt));
  parentPort.postMessage({done: true});
} else if (require.main === module) {
  const [cmd, input, output] = process.argv.slice(2);
  if (cmd === 'run') {
    const worlds = Number(arg('worlds', 64)), shard = Number(arg('shard', 0)), of = Number(arg('of', 1)), threads = Number(arg('threads', 4));
    const salt = Number(arg('salt', 0x0a70)), humanFile = arg('human', null);
    const humanModel = humanFile ? JSON.parse(fs.readFileSync(humanFile, 'utf8')) : null;
    const {deals, counts} = usableDeals(JSON.parse(fs.readFileSync(input, 'utf8')));
    const mine = deals.filter((_, i) => i % of === shard), started = Date.now();
    console.log(JSON.stringify({...counts, usable: deals.length, shardDeals: mine.length}));
    const out = fs.createWriteStream(output);
    let done = 0, rows = 0;
    Promise.all(Array.from({length: threads}, (_, w) => new Promise((resolve, reject) => {
      const part = mine.filter((_, i) => i % threads === w);
      const worker = new Worker(__filename, {workerData: {role: 'autopsy', dealsJson: JSON.stringify(part), worlds, salt, humanModel}});
      worker.on('message', m => { if (m.done) return; out.write(JSON.stringify(m) + '\n'); if (++rows % 500 === 0) console.log(`${rows} positions, ${((Date.now() - started) / 60000).toFixed(1)} min`); });
      worker.on('error', reject); worker.on('exit', c => c ? reject(Error('worker exit ' + c)) : resolve());
    }))).then(() => { out.end(); console.log(JSON.stringify({rows, minutes: +((Date.now() - started) / 60000).toFixed(2), worlds, human: !!humanFile})); },
      e => { console.error(e.message); process.exit(1); });
  } else { console.error('usage: run <matches.json> <out.jsonl> [--worlds W --shard i --of n --threads k --human m.json --salt n]'); process.exit(2); }
}
module.exports = {usableDeals, positionsOf, evaluate, legalOf};
