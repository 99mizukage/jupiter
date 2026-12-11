'use strict';
// Bench of idea 1 (Experiments PROTOCOL of 11.12.2026). Deals without raises. Our side reviews each of its moves with cards in
// the stock on W play-out worlds (the pilot's world sampler) and plays the move that wins most deals (ties: point margin);
// with an empty stock it plays exactly (solveTail). Arm M: the opponent inside the play-outs is the pilot policy (mirror);
// arm H: the model of people (study/human.cjs). The two arms play the same deals against the same opponent with the same
// random numbers. Opponents: 'person' (the model, a move drawn by its probabilities) or 'mirror' (the pilot policy).
//   node study/people-bench.cjs run --model m.json --from S --seeds n --worlds W --opponent person|mirror --out v.json [--threads 4 --net E.json]
//   With --ours E.json the two arms play the opponent of the play-outs by the model of people; arm H plays our side with network E.
//   With --net the arms are the shipped network (M) and network E (H) in the play-outs of the two sides, each arm without the model of people.
//   node study/people-bench.cjs compare v.json   (H − M paired by seed, mean of the two seats; 95 % by resampling seeds)
const {Worker, isMainThread, workerData, parentPort} = require('worker_threads');
const fs = require('fs'), path = require('path');
const CORE = path.join(__dirname, '..', 'core');
const S = require(path.join(CORE, 'outputs/trio-agent/simulator.cjs'));
const {classifyHand} = require(path.join(CORE, 'outputs/trio-agent/combinations.cjs'));
const N = require(path.join(CORE, 'work/neural-policy.cjs'));
const P = require(path.join(CORE, 'work/arena-playout.cjs'));
const {solveTail} = require(path.join(CORE, 'work/arena-endgame-fast.cjs'));
const H = require('./human.cjs');

const SALT = 0x9e0b;
const logit = q => { const p = Math.min(1 - 1e-3, Math.max(1e-3, q)); return Math.log(p / (1 - p)); };
const softmax = v => { const mx = Math.max(...v), e = v.map(x => Math.exp(x - mx)), s = e.reduce((a, b) => a + b, 0); return e.map(x => x / s); };
const legalOf = (state, player) => S.legalActions(state, player).filter(a => a.cards);

// The model person on the bench: a move drawn by the model's probabilities with the deal's own random numbers.
function person(model, net, pilot, rng) {
  return (state, player) => {
    const legal = legalOf(state, player);
    if (legal.length < 2 || legal.some(a => !['lead', 'play'].includes(a.type))) return pilot(state, player);
    const view = P.playoutView(state, player);
    const z = legal.map(a => logit(net.predict(N.fastFeatures(view, {...a, player: 0}))));
    const p = softmax(H.scores(model, state.table ? 'response' : 'lead', state.stock.length, z, legal.map(a => H.styleOf(state, player, a))));
    let u = rng(), i = 0;
    while (i < p.length - 1 && u >= p[i]) { u -= p[i]; i++; }
    return {...legal[i], player: 0};
  };
}

// Our move: exact with an empty stock, else the best of the play-outs on W worlds (inside them we are seat 0 of the view).
function ours(state, me, inner, worlds, pilot) {
  const legal = legalOf(state, me);
  if (legal.length < 2 || legal.some(a => !['lead', 'play'].includes(a.type))) return pilot(state, me);
  if (!state.stock.length) {
    let best = null, top = -Infinity;
    for (const a of legal) {
      const next = S.step({...state, events: []}, {...a, player: me});
      let v;
      if (next.phase === 'finished') v = next.result.winner === null ? 0 : next.result.winner === me ? 1e6 : -1e6;
      else { const t = solveTail({hands: next.hands, table: next.table, leader: next.leader, scores: next.scores, trump: next.trump}, me); v = t.status === 'exact' ? t.outcome * 1e3 + t.pointMargin : -1e9; }
      if (v > top) { top = v; best = a; }
    }
    return {...best, player: 0};
  }
  const view = P.playoutView(state, me), cands = legal.map(a => ({...a, player: 0}));
  const r = P.evaluateCandidates(view, cands, inner, {maxMs: Infinity, minWorlds: worlds, maxWorlds: worlds, seedSalt: SALT});
  if (r.status !== 'estimated') return pilot(state, me);
  let b = 0;
  r.means.forEach((m, i) => { if (m > r.means[b] || (m === r.means[b] && r.pointMeans[i] > r.pointMeans[b])) b = i; });
  return cands[b];
}

function deal(seed, me, decide, opponent) {
  let state = S.createDeal({seed, site: 'arena', leader: seed & 1});
  const rng = S.random(seed * 2 + me + 0x51de);
  for (let n = 0; n < 400; n++) {
    if (state.phase === 'finished') { const w = state.result.winner; return w === null ? 0.5 : Number(w === me); }
    if (state.phase === 'unresolved') return null;
    if (state.hands.some(h => classifyHand(h, state.trump) === 'quintet')) { state = S.advance({...state, events: []}, undefined, rng); continue; }
    const player = state.table ? 1 - state.table.player : state.leader;
    const action = player === me ? decide(state, player) : opponent(state, player);
    state = S.step({...state, events: []}, {...action, player});
  }
  throw Error('deal did not end');
}

function arg(name, fallback) { const i = process.argv.indexOf('--' + name); return i > 0 ? process.argv[i + 1] : fallback; }

if (!isMainThread && workerData?.role === 'people-bench') {
  const {model, seeds, worlds, opponentKind, netE, oursOnly} = workerData;
  const B = require(path.join(CORE, 'work/arena-browser.cjs'));
  const qnet = JSON.parse(fs.readFileSync(path.join(CORE, 'outputs/arena-qnet/qnet.folded.json'), 'utf8'));
  const pilot = B.playoutPolicy(qnet), net = N.compile(qnet), people = H.policy(model, pilot);
  // --net (idea 3): arm M = play-outs with the shipped network on the two sides, arm H = the same with network E; no model of people inside
  const pilotE = netE ? B.playoutPolicy(netE) : null;
  // --ours (ideas 1+3): the two arms keep the model of people for the opponent; arm H plays our side of the play-outs with network E
  const innerM = oursOnly ? (s, p) => p === 0 ? pilot(s, p) : people(s, p) : pilot;
  const innerH = oursOnly ? (s, p) => p === 0 ? pilotE(s, p) : people(s, p) : netE ? pilotE : (s, p) => p === 0 ? pilot(s, p) : people(s, p);
  const rows = [];
  for (const seed of seeds) for (const me of [0, 1]) {
    const vals = [];
    for (const inner of [innerM, innerH]) {
      const opp = opponentKind === 'mirror' ? pilot : person(model, net, pilot, S.random(seed * 7 + me + 0x0bb0));
      vals.push(deal(seed, me, (s, p) => ours(s, p, inner, worlds, pilot), opp));
    }
    if (vals.every(v => v !== null)) rows.push([seed, me, vals[0], vals[1]]);
    parentPort.postMessage({progress: 1});
  }
  parentPort.postMessage({rows});
} else if (require.main === module) {
  const cmd = process.argv[2];
  if (cmd === 'run') {
    const model = JSON.parse(fs.readFileSync(arg('model'), 'utf8')), from = Number(arg('from')), count = Number(arg('seeds'));
    const worlds = Number(arg('worlds', 128)), opponentKind = arg('opponent', 'person'), threads = Number(arg('threads', 4)), out = arg('out');
    const oursOnly = !!arg('ours'), netE = arg('net') || arg('ours') ? JSON.parse(fs.readFileSync(arg('net') || arg('ours'), 'utf8')) : null;
    if (!(from >= 1 && count >= 1) || !['person', 'mirror'].includes(opponentKind) || !out) { console.error('bad arguments'); process.exit(2); }
    const seeds = Array.from({length: count}, (_, i) => from + i), t0 = Date.now();
    let done = 0;
    Promise.all(Array.from({length: threads}, (_, w) => new Promise((resolve, reject) => {
      const worker = new Worker(__filename, {workerData: {role: 'people-bench', model, worlds, opponentKind, netE, oursOnly, seeds: seeds.filter((_, i) => i % threads === w)}});
      worker.on('message', m => { if (m.progress) { if (++done % 20 === 0) console.log(`${done} deals x2, ${((Date.now() - t0) / 60000).toFixed(1)} min`); } else resolve(m.rows); });
      worker.once('error', reject);
    }))).then(parts => {
      const rows = parts.flat().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
      fs.writeFileSync(out, JSON.stringify(rows));
      console.log(JSON.stringify({deals: rows.length, minutes: +((Date.now() - t0) / 60000).toFixed(2), opponent: opponentKind, worlds}));
    }, e => { console.error(e.message); process.exit(1); });
  } else if (cmd === 'compare') {
    const rows = process.argv.slice(3).flatMap(f => JSON.parse(fs.readFileSync(f, 'utf8')));
    const bySeed = new Map();
    for (const [seed, , m, h] of rows) bySeed.set(seed, (bySeed.get(seed) || []).concat([[m, h]]));
    const d = [...bySeed.values()].map(x => x.reduce((s, [m, h]) => s + h - m, 0) / x.length), n = d.length, mean = d.reduce((a, b) => a + b, 0) / n;
    const sd = Math.sqrt(d.reduce((a, b) => a + (b - mean) ** 2, 0) / (n - 1));
    const R = S.random(20261211), boot = [];
    for (let i = 0; i < 10000; i++) { let s = 0; for (let j = 0; j < n; j++) s += d[Math.floor(R() * n)]; boot.push(s / n); }
    boot.sort((a, b) => a - b);
    const avg = k => rows.reduce((s, r) => s + r[k], 0) / rows.length;
    console.log(JSON.stringify({seeds: n, deals: rows.length, M: +avg(2).toFixed(4), H: +avg(3).toFixed(4), diff: +mean.toFixed(4), sd: +sd.toFixed(4),
      p05: +boot[499].toFixed(4), p025: +boot[249].toFixed(4), p975: +boot[9749].toFixed(4)}));
  } else { console.error('usage: run ... | compare <v.json> ...'); process.exit(2); }
}
module.exports = {ours, person, deal};
