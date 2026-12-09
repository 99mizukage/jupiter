'use strict';
// Plays a version of the core on the hard positions (study/hardset.cjs) with the site's budget, for study/hardset-score.cjs.
// Each position is one move of the hidden page: setThinkBudget(think), setParallelScale(scale), then
// chooseAction(model, observation, legal, trace, {rolloutReviews: true}). Date.now in each worker thread is virtual:
// start + this thread's CPU time x R, R = this thread's play-out speed on the 171 check positions / 339 (one worker of the
// hidden page in Chromium on the same positions). R is measured after a warm-up (JIT, steady processor) and again every 50
// positions, so a time budget buys the work it buys on the site whatever the machine. Not bit-exact between runs: a choice
// carries the budget noise a live move has.
//   node study/hardset-play.cjs <positions.json> <out.jsonl> [--core core] [--think 3000] [--scale 2.5] [--warmup 60]
//        [--shard i --of n --threads k --every m]
const {Worker, isMainThread, workerData, parentPort} = require('worker_threads');
const fs = require('fs'), path = require('path');

const CHROME_WORKER_WPS = 339, CAL_EVERY = 50, CAL_WORLDS = 4;
const same = (a, b) => Array.isArray(a) && Array.isArray(b) && a.length === b.length && a.every(c => b.includes(c));
function arg(name, fallback) { const i = process.argv.indexOf('--' + name); return i > 0 ? process.argv[i + 1] : fallback; }

if (!isMainThread) {
  const {core, think, scale, warmupSec, positions, checkFile} = workerData;
  const B = require(path.join(core, 'work/arena-browser.cjs')), P = require(path.join(core, 'work/arena-playout.cjs'));
  const model = JSON.parse(fs.readFileSync(path.join(core, 'outputs/arena-qnet/qnet.folded.json'), 'utf8'));
  const policy = B.playoutPolicy(model), check = JSON.parse(fs.readFileSync(checkFile, 'utf8'));
  B.setThinkBudget(think);
  B.setParallelScale(scale);
  // Thread CPU clock. A step more than 50 ms ahead of the real time that passed is cut to it (the counter once jumped by
  // hours on a laptop); the 50 ms slack keeps coarse counters (15.6 ms steps on Windows) from losing time.
  const realNow = Date.now.bind(Date), raw = () => { const u = process.threadCpuUsage(); return (u.user + u.system) / 1000; };
  let lastRaw = raw(), lastWall = performance.now(), cpu = 0;
  const cpuMs = () => {
    const r = raw(), w = performance.now(), dw = w - lastWall;
    const d = r - lastRaw;
    cpu += !Number.isFinite(d) ? 0 : d < 0 || d > dw + 50 ? Math.max(0, Math.min(d, dw)) : d;
    lastRaw = r; lastWall = w;
    return cpu;
  };
  let vBase = realNow(), cBase = cpuMs(), R = 1;
  Date.now = () => vBase + (cpuMs() - cBase) * R;
  const setRate = r => { vBase = Date.now(); cBase = cpuMs(); R = r; };
  const calibrate = () => {
    let worlds = 0;
    const c0 = cpuMs();
    for (const p of check) worlds += P.evaluateCandidates({...p.observation, value: {agreed: 1, lastProposer: null, pending: null}}, p.legal, policy,
      {maxMs: Infinity, minWorlds: 1, maxWorlds: CAL_WORLDS}).worlds || 0;
    return worlds / ((cpuMs() - c0) / 1000) / CHROME_WORKER_WPS;
  };
  const w0 = realNow();
  do setRate(calibrate()); while (realNow() - w0 < warmupSec * 1000);
  positions.forEach((p, i) => {
    if (i && i % CAL_EVERY === 0) setRate(calibrate());
    const trace = {legalCount: p.legal.length}, t = Date.now();
    try {
      const action = B.chooseAction(model, p.observation, p.legal, trace, {rolloutReviews: true});
      const check = trace.leadPlayouts || trace.answerPlayouts, checkMs = check?.elapsedMs;
      // site time: the play-out check of a lead or plain answer runs on the page's workers, so that part counts 1 / scale
      const siteMs = Date.now() - t - (Number.isFinite(checkMs) ? checkMs * (1 - 1 / scale) : 0);
      parentPort.postMessage({id: p.id, choice: p.legal.findIndex(a => same(a.cards, action?.cards)), method: trace.method ?? null,
        siteMs: Math.round(siteMs), worlds: check?.worlds ?? null, R: +R.toFixed(4)});
    } catch (error) {
      parentPort.postMessage({id: p.id, choice: -1, error: String(error?.message || error).slice(0, 200)});
    }
  });
} else if (require.main === module) {
  const [input, output] = process.argv.slice(2);
  const core = path.resolve(arg('core', path.join(__dirname, '..', 'core'))), think = Number(arg('think', 3000)), scale = Number(arg('scale', 2.5));
  const warmupSec = Number(arg('warmup', 60)), shard = Number(arg('shard', 0)), of = Number(arg('of', 1)), threads = Number(arg('threads', 4));
  const every = Number(arg('every', 1)), checkFile = path.join(__dirname, '..', 'check', 'positions.json');
  if (!input || !output || !(think >= 100) || !(scale >= 1)) {
    console.error('usage: hardset-play.cjs <positions.json> <out.jsonl> [--core dir --think ms --scale W --warmup s --shard i --of n --threads k --every m]');
    process.exit(2);
  }
  const mine = JSON.parse(fs.readFileSync(input, 'utf8')).filter((_, i) => i % every === 0).filter((_, i) => i % of === shard);
  const results = new Map(), started = Date.now();
  let done = 0;
  const runs = Array.from({length: threads}, (_, w) => new Promise((resolve, reject) => {
    const worker = new Worker(__filename, {workerData: {core, think, scale, warmupSec, checkFile, positions: mine.filter((_, i) => i % threads === w)}});
    worker.on('message', r => {
      results.set(r.id, r);
      if (++done % 100 === 0 || done === mine.length) console.log(`${done}/${mine.length} positions, ${((Date.now() - started) / 60000).toFixed(1)} min`);
    });
    worker.on('error', reject);
    worker.on('exit', code => code ? reject(Error('worker exit ' + code)) : resolve());
  }));
  Promise.all(runs).then(() => {
    const rows = mine.map(p => results.get(p.id));
    fs.mkdirSync(path.dirname(path.resolve(output)), {recursive: true});
    fs.writeFileSync(output, rows.map(r => JSON.stringify(r)).join('\n') + '\n');
    const median = xs => { const s = xs.filter(Number.isFinite).sort((a, b) => a - b); return s.length ? s[s.length >> 1] : null; };
    const methods = {};
    for (const r of rows) if (r.choice >= 0) methods[r.method] = (methods[r.method] || 0) + 1;
    console.log(JSON.stringify({positions: rows.length, chosen: rows.filter(r => r.choice >= 0).length, errors: rows.filter(r => r.error).length,
      think, scale, threads, wallMin: +((Date.now() - started) / 60000).toFixed(2), siteMsMedian: median(rows.map(r => r.siteMs)),
      siteMsMax: Math.max(...rows.map(r => r.siteMs ?? 0)), rMedian: median(rows.map(r => r.R)), methods, node: process.version, arch: process.arch}));
  }, error => { console.error(error.message); process.exit(1); });
}
