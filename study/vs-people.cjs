'use strict';
// One version of the core against the model person (person() of study/people-bench.cjs), deal by deal. The version plays with its
// whole controller, its own think budget and parallel scale W, on the virtual clock of study/versus.cjs (thread CPU time x R, R
// measured with the play-out policy of core/ before every deal, so two versions get the same clock). The model person draws his
// moves with the deal's own random numbers, never the numbers of the version's play-outs. No raises: every deal is worth one point.
// Two versions run on the same seeds and seats make a paired comparison (compare). Logs print counts and timings only.
//   node study/vs-people.cjs run <core-dir> --model people-model.json --from S --seeds n --think ms --scale W --threads k --out v.json
//   node study/vs-people.cjs compare <a.json> <b.json>      -> the difference b - a by seed, bootstrap over seeds
const {Worker, isMainThread, workerData, parentPort} = require('worker_threads');
const fs = require('fs'), path = require('path');
const CORE = path.join(__dirname, '..', 'core');
const S = require(path.join(CORE, 'outputs/trio-agent/simulator.cjs'));
const {classifyHand} = require(path.join(CORE, 'outputs/trio-agent/combinations.cjs'));

// The virtual clock of study/versus.cjs (same constants).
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

// One deal: the version at seat me, the model person at the other seat. 1 won, 0 lost, 0.5 drawn, null unresolved.
function deal(seed, me, C, opponent, W) {
  let state = S.createDeal({seed, site: 'arena', leader: seed & 1});
  const rng = S.random(seed * 2 + me + 0x51de), ms = [];
  for (let n = 0; n < 400; n++) {
    if (state.phase === 'finished') { const w = state.result.winner; return {value: w === null ? 0.5 : Number(w === me), ms}; }
    if (state.phase === 'unresolved') return {value: null, ms};
    if (state.hands.some(h => classifyHand(h, state.trump) === 'quintet')) { state = S.advance({...state, events: []}, undefined, rng); continue; }
    const player = state.table ? 1 - state.table.player : state.leader;
    let action;
    if (player === me) {
      const observation = S.observation(state, player);
      const view = {...observation, player: 0, leader: Number(state.leader !== player), scores: [state.scores[player], state.scores[1 - player]],
        playedByPlayer: [state.taken[player], state.taken[1 - player]], table: state.table ? {...state.table, player: 1} : null};
      const moves = S.legalActions(state, player).filter(a => a.cards).map(a => ({...a, player: 0}));
      const t = Date.now(), trace = {};
      action = C.chooseAction(C.model, view, moves, trace, {rolloutReviews: true});
      const checkMs = (trace.leadPlayouts || trace.answerPlayouts)?.elapsedMs; // as in versus.cjs: the workers' check counts 1 / W
      ms.push(Math.round(Date.now() - t - (Number.isFinite(checkMs) ? checkMs * (1 - 1 / W) : 0)));
    } else action = opponent(state, player);
    state = S.step({...state, events: []}, {...action, player});
  }
  throw Error('deal did not end');
}

function arg(name, fallback) { const i = process.argv.indexOf('--' + name); return i > 0 ? process.argv[i + 1] : fallback; }

if (!isMainThread && workerData?.role === 'vs-people') {
  const {root, people, seeds, think, scale} = workerData;
  const PB = require('./people-bench.cjs'), N = require(path.join(CORE, 'work/neural-policy.cjs')), P = require(path.join(CORE, 'work/arena-playout.cjs'));
  const B0 = require(path.join(CORE, 'work/arena-browser.cjs'));
  const qnet0 = JSON.parse(fs.readFileSync(path.join(CORE, 'outputs/arena-qnet/qnet.folded.json'), 'utf8'));
  const pilot0 = B0.playoutPolicy(qnet0), net0 = N.compile(qnet0);
  const positions = JSON.parse(fs.readFileSync(path.join(__dirname, '..', 'check', 'positions.json'), 'utf8'));
  const B = require(path.join(root, 'work/arena-browser.cjs'));
  if (B === B0) throw Error('the version must be another directory than core/');
  B.setThinkBudget(think); B.setParallelScale(scale);
  const C = {chooseAction: B.chooseAction, model: JSON.parse(fs.readFileSync(path.join(root, 'outputs/arena-qnet/qnet.folded.json'), 'utf8'))};
  installClock();
  const w0 = realNow(); let r;
  do r = calibrate(pilot0, P, positions); while (realNow() - w0 < WARMUP_SEC * 1000);
  setRate(r);
  const rows = [];
  for (const seed of seeds) for (const me of [0, 1]) {
    setRate(calibrate(pilot0, P, positions));
    // the model person of the people bench, with its random numbers per deal (people-bench.cjs)
    const {value, ms} = deal(seed, me, C, PB.person(people, net0, pilot0, S.random(seed * 7 + me + 0x0bb0)), scale);
    rows.push([seed, me, value, ms.length, ms.length ? Math.max(...ms) : 0, ms.reduce((a, b) => a + b, 0)]);
    parentPort.postMessage({progress: 1});
  }
  parentPort.postMessage({rows});
} else if (require.main === module) {
  const cmd = process.argv[2];
  if (cmd === 'run') {
    const root = path.resolve(process.argv[3]), people = JSON.parse(fs.readFileSync(arg('model'), 'utf8'));
    const from = Number(arg('from')), count = Number(arg('seeds')), think = Number(arg('think')), scale = Number(arg('scale'));
    const threads = Number(arg('threads', 4)), out = arg('out');
    if (!(from >= 1 && count >= 1 && think >= 100 && scale >= 1 && threads >= 1) || !out) { console.error('bad arguments'); process.exit(2); }
    const seeds = Array.from({length: count}, (_, i) => from + i), t0 = realNow();
    let done = 0;
    Promise.all(Array.from({length: Math.min(threads, count)}, (_, w) => new Promise((resolve, reject) => {
      const worker = new Worker(__filename, {workerData: {role: 'vs-people', root, people, think, scale, seeds: seeds.filter((_, i) => i % threads === w)}});
      worker.on('message', m => { if (m.progress) { if (++done % 20 === 0) console.log(`${done} deals, ${((realNow() - t0) / 60000).toFixed(1)} min`); } else resolve(m.rows); });
      worker.once('error', reject);
    }))).then(parts => {
      const rows = parts.flat().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
      fs.writeFileSync(out, JSON.stringify(rows));
      console.log(JSON.stringify({deals: rows.length, unresolved: rows.filter(r => r[2] === null).length, maxMs: Math.max(...rows.map(r => r[4])),
        minutes: +((realNow() - t0) / 60000).toFixed(2), think, scale}));
    }, e => { console.error(e.message); process.exit(1); });
  } else if (cmd === 'compare') {
    const [a, b] = process.argv.slice(3, 5).map(f => JSON.parse(fs.readFileSync(f, 'utf8')));
    const key = r => r[0] + ':' + r[1], A = new Map(a.map(r => [key(r), r[2]]));
    const bySeed = new Map();
    for (const r of b) { const x = A.get(key(r)); if (x == null || r[2] == null) continue; bySeed.set(r[0], (bySeed.get(r[0]) || []).concat([[x, r[2]]])); }
    const pairs = [...bySeed.values()].flat(), d = [...bySeed.values()].map(x => x.reduce((s, [p, q]) => s + q - p, 0) / x.length);
    const n = d.length, mean = d.reduce((s, x) => s + x, 0) / n, sd = Math.sqrt(d.reduce((s, x) => s + (x - mean) ** 2, 0) / (n - 1));
    const R = S.random(20261212), boot = [];
    for (let i = 0; i < 10000; i++) { let s = 0; for (let j = 0; j < n; j++) s += d[Math.floor(R() * n)]; boot.push(s / n); }
    boot.sort((x, y) => x - y);
    const avg = k => pairs.reduce((s, p) => s + p[k], 0) / pairs.length;
    console.log(JSON.stringify({seeds: n, deals: pairs.length, a: +avg(0).toFixed(4), b: +avg(1).toFixed(4), diff: +mean.toFixed(4), sd: +sd.toFixed(4),
      p025: +boot[249].toFixed(4), p975: +boot[9749].toFixed(4)}));
  } else { console.error('usage: run <core-dir> ... | compare <a.json> <b.json>'); process.exit(2); }
}
