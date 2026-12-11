'use strict';
// Bench on real recorded deals (new idea 5 of 12.12.2026). The positions are the open-card autopsy's (study/autopsy.cjs: our
// decisions with cards in the stock and 2+ legal moves in the played-out deals, the same list and order). A version of the core
// chooses its move at every position with its own think budget and parallel scale on the virtual clock of study/vs-people.cjs;
// the autopsy rows give each legal move's value on hindsight worlds, so a version's choices can be scored against the move
// really played or against another version's on the same positions (compare). Logs print counts and timings only.
//   node study/realdeals.cjs choose data/matches.json <core-dir> out/choices.jsonl --think ms --scale W [--shard i --of n --threads k]
//   node study/realdeals.cjs compare <autopsy.jsonl> <choices-a.jsonl> <choices-b.jsonl>   -> b - a by position, bootstrap by deal
const fs = require('fs'), path = require('path');
const {Worker, isMainThread, workerData, parentPort} = require('worker_threads');
const CORE = path.join(__dirname, '..', 'core');
const S = require(path.join(CORE, 'outputs/trio-agent/simulator.cjs'));

// The virtual clock of study/versus.cjs (same constants as study/vs-people.cjs).
const WARMUP_SEC = Number(process.env.VS_WARMUP_SEC ?? 60), CAL_WORLDS = 4, CHROME_WORKER_WPS = 339;
const realNow = Date.now.bind(Date);
const rawCpu = () => { const u = process.threadCpuUsage(); return (u.user + u.system) / 1000; };
let lastRaw = rawCpu(), lastWall = performance.now(), cpuAcc = 0;
function cpuMs() {
  const r = rawCpu(), w = performance.now(), dw = w - lastWall;
  let d = r - lastRaw;
  if (!Number.isFinite(d) || d < 0 || d > dw + 50) d = Number.isFinite(d) ? Math.max(0, Math.min(d, dw)) : 0;
  lastRaw = r; lastWall = w; cpuAcc += d;
  return cpuAcc;
}
let vBase = realNow(), cBase = cpuMs(), RATE = 1;
const installClock = () => { Date.now = () => vBase + (cpuMs() - cBase) * RATE; };
function setRate(r) { const v = Date.now(); vBase = v; cBase = cpuMs(); RATE = r; }
function calibrate(policy, P, positions) {
  let worlds = 0; const c0 = cpuMs();
  for (const p of positions) worlds += P.evaluateCandidates({...p.observation, value: {agreed: 1, lastProposer: null, pending: null}}, p.legal, policy,
    {maxMs: Infinity, minWorlds: 1, maxWorlds: CAL_WORLDS}).worlds || 0;
  return worlds / ((cpuMs() - c0) / 1000) / CHROME_WORKER_WPS;
}
const same = (a, b) => a.length === b.length && a.every(c => b.includes(c));
function arg(name, fallback) { const i = process.argv.indexOf('--' + name); return i > 0 ? process.argv[i + 1] : fallback; }

if (!isMainThread && workerData?.role === 'realdeals') {
  const {root, dealsJson, think, scale} = workerData;
  const A = require('./autopsy.cjs'), P = require(path.join(CORE, 'work/arena-playout.cjs')), B0 = require(path.join(CORE, 'work/arena-browser.cjs'));
  const pilot0 = B0.playoutPolicy(JSON.parse(fs.readFileSync(path.join(CORE, 'outputs/arena-qnet/qnet.folded.json'), 'utf8')));
  const checks = JSON.parse(fs.readFileSync(path.join(__dirname, '..', 'check', 'positions.json'), 'utf8'));
  const B = require(path.join(root, 'work/arena-browser.cjs'));
  if (B === B0) throw Error('the version must be another directory than core/');
  B.setThinkBudget(think); B.setParallelScale(scale);
  const model = JSON.parse(fs.readFileSync(path.join(root, 'outputs/arena-qnet/qnet.folded.json'), 'utf8'));
  installClock();
  const w0 = realNow(); let r;
  do r = calibrate(pilot0, P, checks); while (realNow() - w0 < WARMUP_SEC * 1000);
  setRate(r);
  let n = 0;
  for (const d of JSON.parse(dealsJson)) for (const p of A.positionsOf(d)) {
    if (n++ % 25 === 0) setRate(calibrate(pilot0, P, checks)); // R again every 25 positions (the clock of versus measures it per deal)
    const o = d.steps[p.k].o, trace = {}, t = Date.now();
    let choice = null, error = null;
    try {
      const move = B.chooseAction(model, o, p.legal.map(a => ({...a, player: 0})), trace, {rolloutReviews: true});
      choice = p.legal.findIndex(a => same(a.cards, move.cards));
    } catch (e) { error = String(e.message).slice(0, 80); }
    const checkMs = (trace.leadPlayouts || trace.answerPlayouts)?.elapsedMs; // the workers' check counts 1 / W, as in versus
    parentPort.postMessage({id: p.id, choice, method: trace.method ?? null, ms: Math.round(Date.now() - t - (Number.isFinite(checkMs) ? checkMs * (1 - 1 / scale) : 0)), ...(error ? {error} : {})});
  }
  parentPort.postMessage({done: true});
} else if (require.main === module) {
  const cmd = process.argv[2];
  if (cmd === 'choose') {
    const [input, rootArg, output] = process.argv.slice(3, 6), root = path.resolve(rootArg);
    const think = Number(arg('think')), scale = Number(arg('scale')), shard = Number(arg('shard', 0)), of = Number(arg('of', 1)), threads = Number(arg('threads', 4));
    if (!(think >= 100 && scale >= 1 && of >= 1 && shard >= 0 && shard < of && threads >= 1) || !output) { console.error('bad arguments'); process.exit(2); }
    const A = require('./autopsy.cjs');
    const {deals} = A.usableDeals(JSON.parse(fs.readFileSync(input, 'utf8')));
    const mine = deals.filter((_, i) => i % of === shard), started = realNow(), out = fs.createWriteStream(output);
    console.log(JSON.stringify({usable: deals.length, shardDeals: mine.length}));
    let rows = 0;
    Promise.all(Array.from({length: Math.min(threads, mine.length)}, (_, w) => new Promise((resolve, reject) => {
      const part = mine.filter((_, i) => i % threads === w);
      const worker = new Worker(__filename, {workerData: {role: 'realdeals', root, dealsJson: JSON.stringify(part), think, scale}});
      worker.on('message', m => { if (m.done) return; out.write(JSON.stringify(m) + '\n'); if (++rows % 500 === 0) console.log(`${rows} positions, ${((realNow() - started) / 60000).toFixed(1)} min`); });
      worker.on('error', reject); worker.on('exit', c => c ? reject(Error('worker exit ' + c)) : resolve());
    }))).then(() => { out.end(); console.log(JSON.stringify({rows, minutes: +((realNow() - started) / 60000).toFixed(2), think, scale})); },
      e => { console.error(e.message); process.exit(1); });
  } else if (cmd === 'compare') {
    const [autopsyFile, aFile, bFile] = process.argv.slice(3, 6);
    const rowsOf = f => new Map(fs.readFileSync(f, 'utf8').split('\n').filter(Boolean).map(l => JSON.parse(l)).map(r => [r.id, r]));
    const H = rowsOf(autopsyFile), CA = rowsOf(aFile), CB = rowsOf(bFile), byDeal = new Map();
    let n = 0, sa = 0, sb = 0, sp = 0, changed = 0;
    for (const [id, h] of H) {
      const a = CA.get(id), b = CB.get(id);
      if (h.status !== 'estimated' || !a || !b || a.choice == null || b.choice == null || a.choice < 0 || b.choice < 0) continue;
      const va = h.means[a.choice], vb = h.means[b.choice], vp = h.means[h.played];
      n++; sa += va; sb += vb; sp += vp; if (a.choice !== b.choice) changed++;
      const x = byDeal.get(h.deal) || [0, 0]; x[0] += vb - va; x[1]++; byDeal.set(h.deal, x);
    }
    const g = [...byDeal.values()], R = S.random(20261212), boot = [];
    for (let i = 0; i < 10000; i++) { let s = 0, c = 0; for (let j = 0; j < g.length; j++) { const x = g[Math.floor(R() * g.length)]; s += x[0]; c += x[1]; } boot.push(s / c); }
    boot.sort((x, y) => x - y);
    const r4 = x => +x.toFixed(4);
    console.log(JSON.stringify({positions: n, deals: g.length, changed, played: r4(sp / n), a: r4(sa / n), b: r4(sb / n), diff: r4((sb - sa) / n),
      p025: r4(boot[249]), p975: r4(boot[9749])}));
  } else { console.error('usage: choose <matches.json> <core-dir> <out.jsonl> --think ms --scale W [...] | compare <autopsy.jsonl> <a.jsonl> <b.jsonl>'); process.exit(2); }
}
