'use strict';
// 19.12.2026, point 5 (more calculation per move): how much win chance the move chosen by each version of the core gives away, on the
// same positions, against an oracle that values every legal move on many worlds. A deal-share bench cannot see effects of a few tenths
// of a percentage point at 1 024 matches; a per-move regret paired by position can.
// Positions: a deal by harbor rules, the two sides moving by the harbor network of GEN_CORE (the opponent letting cheap single leads go as the
// play-outs' rule В does); the first decision of seat 0 at stock > 2 with more than one move where a coin of 1/4 falls (another deal of the
// same seed when none does). Each VARIANT (name:core:think-ms:extend-ms) chooses its move as the candidate side of harbor-opponent does
// (core + harbor-give, virtual clock = thread CPU x R, R re-measured before every position, parallel scale PARALLEL). The clock: thread CPU x R from CAL_CORE (see below). The oracle core
// plays every legal move (lead, beat or give) on ORACLE_WORLDS shared worlds with the core's own play-outs; regret = best mean - mean of
// the chosen move. Records leave only sealed (workflow harbor-regret).
// Usage: node study/harbor-regret.cjs <out-dir> <start-seed> <count> <workers>
const { Worker, isMainThread, workerData, parentPort } = require('node:worker_threads');
const fs = require('node:fs'), path = require('node:path');
const VARIANTS = String(process.env.VARIANTS || '').split(',').filter(Boolean).map(v => { const [name, core, think, extend] = v.split(':'); return { name, core, think: Number(think), extend: Number(extend || 0) }; });
const GEN_CORE = process.env.GEN_CORE || 'core-harbor-cnvf', ORACLE_CORE = process.env.ORACLE_CORE || 'core-harbor-cnvf';
// The clock is calibrated on ONE reference core for every variant (as harbor-opponent: its incumbent core-harbor), so a faster core
// gets more worlds in the same site time instead of a faster clock.
const CAL_CORE = process.env.CAL_CORE || 'core-harbor';
const ORACLE_WORLDS = Number(process.env.ORACLE_WORLDS || 2048), PARALLEL = Number(process.env.PARALLEL || 1.8), WARMUP_SEC = Number(process.env.WARMUP_SEC || 60), CAL_WORLDS = 4;
if (!VARIANTS.length || VARIANTS.some(v => !v.name || !v.core || !(v.think >= 100) || !(v.extend >= 0))) throw Error('VARIANTS name:core:think-ms:extend-ms,...');
if (!(ORACLE_WORLDS >= 64) || !(PARALLEL >= 1)) throw Error('ORACLE_WORLDS >= 64, PARALLEL >= 1');

// Virtual clock (copy of harbor-opponent.cjs): site ms = thread CPU ms x R, R = play-out speed on check/positions.json / 339.
const realNow = Date.now.bind(Date), CHROME_WORKER_WPS = 339;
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
const setRate = r => { const v = Date.now(); vBase = v; cBase = cpuMs(); RATE = r; };
function calibrate(root, model) {
  const P = require(path.join(root, 'work/arena-playout.cjs')), B = require(path.join(root, 'work/arena-browser.cjs')), policy = B.playoutPolicy(model);
  const positions = calibrate.positions || (calibrate.positions = JSON.parse(fs.readFileSync(path.join(__dirname, '..', 'check', 'positions.json'), 'utf8')));
  let worlds = 0; const c0 = cpuMs();
  for (const p of positions) worlds += P.evaluateCandidates({ ...p.observation, value: { agreed: 1, lastProposer: null, pending: null } }, p.legal, policy,
    { maxMs: Infinity, minWorlds: 1, maxWorlds: CAL_WORLDS }).worlds || 0;
  return worlds / ((cpuMs() - c0) / 1000) / CHROME_WORKER_WPS;
}

function core(dir) {
  const root = path.resolve(dir), req = f => require(path.join(root, f));
  const B = req('work/arena-browser.cjs'), G = req('work/harbor-give.cjs'), P = req('work/arena-playout.cjs'), S = req('outputs/trio-agent/simulator.cjs');
  const model = JSON.parse(fs.readFileSync(path.join(root, 'outputs/arena-qnet/qnet.folded.json'), 'utf8'));
  const pilot = { choose: B.chooseAction, playoutPolicy: B.playoutPolicy };
  return { root, B, P, S, model, policy: B.playoutPolicy(model), cover: req('outputs/trio-agent/quintet.cjs').cover, classifyHand: req('outputs/trio-agent/combinations.cjs').classifyHand,
    choose: (o, l, t) => G.chooseHarbor(pilot, model, o, l, t, { rolloutReviews: true }) };
}

// A position for seat 0, or null.
function position(gen, seed) {
  const { S, P } = gen, M = require('./match.cjs');
  for (let deal = 0; deal < 8; deal++) {
    const match = M.createMatch({ seed: seed + deal * 7919, firstLeader: (seed + deal) % 2, site: 'harbor', target: 11 });
    let state = S.createDeal(M.dealOptions(match));
    const coin = S.random(seed ^ (0x51ce + deal));
    for (let turn = 0; turn < 60 && state.phase !== 'finished' && state.phase !== 'unresolved'; turn++) {
      if (state.hands.some(h => gen.classifyHand(h, state.trump) === 'quintet')) break; // a five-card suit ends the deal: next deal
      const player = state.table ? 1 - state.table.player : state.leader;
      if (state.stock.length <= 2) break;
      const legal = S.legalActions(state, player).filter(a => a.cards && a.type !== 'quintet');
      if (player === 0 && legal.length > 1 && coin() < 0.25) return { state, deal, turn };
      state = P.playoutStep(state, { ...P.harborNetMove(state, player, player === 1 && P.letsGo(state, seed)), player });
    }
  }
  return null;
}

function solve(task, C, oracle) {
  const pos = position(C.gen, task.seed);
  if (!pos) return { seed: task.seed, issue: 'no-position' };
  const { state } = pos, S = C.gen.S, empty = state.stock.length === 0, player = 0;
  const observation = S.observation(state, player);
  const view = { ...observation, site: 'arena', player: 0, leader: Number(state.leader !== player), scores: [state.scores[0], state.scores[1]],
    playedByPlayer: [state.taken[0], state.taken[1]], table: state.table ? { ...state.table, player: 1 } : null };
  const legal = S.legalActions(state, player);
  const moves = legal.filter(a => a.cards && a.type !== 'beat').map(a => ({ ...a, type: a.type === 'give' ? 'play' : a.type, player: 0 }));
  // the oracle's moves: every legal set as lead / beat / give, the same order for every variant
  const all = legal.filter(a => a.cards && a.type !== 'quintet').map(a => ({ ...a, player: 0 }));
  const keyOf = a => a.type + ':' + [...a.cards].sort().join('');
  const keys = all.map(keyOf);
  const kind = state.table ? 'answer' : 'lead', out = { seed: task.seed, deal: pos.deal, turn: pos.turn, kind, stock: state.stock.length, moves: all.length, variants: {} };
  for (const v of C.variants) {
    v.B.setThinkBudget(v.think); v.B.setParallelScale(PARALLEL); if (v.extend > 0) v.B.setThinkExtension(v.extend);
    setRate(calibrate(C.cal.root, C.cal.model));
    const trace = {}, t = Date.now();
    let move = v.choose(view, moves, trace);
    const ms = Math.round(Date.now() - t);
    if (state.table && move.type === 'play') move = { ...move, type: v.cover(state.table.cards, move.cards, state.trump) !== null ? 'beat' : 'give' };
    const check = trace.leadPlayouts || trace.answerPlayouts;
    out.variants[v.name] = { key: keyOf(move), ms, worlds: check?.worlds ?? null, stopped: check?.adaptiveStop ?? null };
  }
  setRate(1);
  const res = oracle.P.evaluateCandidates(view, all, oracle.policy, { maxMs: Infinity, minWorlds: ORACLE_WORLDS, maxWorlds: ORACLE_WORLDS, seedSalt: 0x0ac1 });
  if (res.status !== 'estimated') return { ...out, issue: 'oracle-' + res.status };
  const best = Math.max(...res.means);
  out.oracle = { worlds: res.worlds, keys, means: res.means.map(m => Math.round(m * 1e4) / 1e4) };
  for (const [name, r] of Object.entries(out.variants)) {
    const i = keys.indexOf(r.key);
    r.regret = i < 0 ? null : Math.round((best - res.means[i]) * 1e4) / 1e4;
  }
  return out;
}

if (!isMainThread) {
  const roots = new Map(), get = dir => roots.get(dir) || (roots.set(dir, core(dir)), roots.get(dir));
  const C = { gen: get(GEN_CORE), cal: get(CAL_CORE), variants: VARIANTS.map(v => ({ ...v, ...get(v.core) })) };
  if (new Set(VARIANTS.map(v => v.core)).size !== VARIANTS.length) throw Error('one core directory per variant (each keeps its own budget)');
  for (const v of C.variants) if (v.extend > 0 && typeof v.B.setThinkExtension !== 'function') throw Error(v.core + ' has no setThinkExtension');
  const oracle = get(ORACLE_CORE);
  installClock();
  const w0 = realNow(); let R;
  do R = calibrate(C.cal.root, C.cal.model); while (realNow() - w0 < WARMUP_SEC * 1000);
  parentPort.on('message', task => {
    if (!task) process.exit(0);
    let result;
    try { result = solve(task, C, oracle); } catch (e) { result = { seed: task.seed, issue: 'error: ' + e.message }; }
    parentPort.postMessage({ result });
  });
  parentPort.postMessage({ ready: true });
} else if (require.main === module) {
  const [outDir] = process.argv.slice(2, 3).map(p => path.resolve(p));
  const [start, count, workers] = process.argv.slice(3, 6).map(Number);
  if (!(start >= 1 && count >= 1 && workers >= 1 && start + count * 101 < 2e9)) throw Error('start, count, workers');
  fs.mkdirSync(outDir, { recursive: true });
  const tasks = Array.from({ length: count }, (_, i) => ({ seed: start + i * 101 })), results = [], t0 = realNow();
  let next = 0;
  const give = w => w.postMessage(next < tasks.length ? tasks[next++] : null);
  Promise.all(Array.from({ length: Math.min(workers, count) }, () => new Promise((resolve, reject) => {
    const w = new Worker(__filename);
    w.on('message', m => { if (m.result) { results.push(m.result); console.log(JSON.stringify({ done: results.length, of: count, sec: Math.round((realNow() - t0) / 1000) })); } give(w); });
    w.once('error', reject);
    w.once('exit', code => code === 0 ? resolve() : reject(Error('worker exit ' + code)));
  }))).then(() => {
    results.sort((a, b) => a.seed - b.seed);
    fs.writeFileSync(path.join(outDir, `regret-${start}-${count}.json`), JSON.stringify({ variants: VARIANTS, genCore: GEN_CORE, oracleCore: ORACLE_CORE, calCore: CAL_CORE, oracleWorlds: ORACLE_WORLDS,
      parallel: PARALLEL, start, count, workers, wallSec: Math.round((realNow() - t0) / 1000), results }) + '\n');
    console.log(JSON.stringify({ written: results.length, issues: results.filter(r => r.issue).length }));
  });
}

module.exports = { position };
