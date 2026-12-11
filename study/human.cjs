'use strict';
// A model of how people play their cards (idea 1 of 11.12.2026), learned from the opponents' moves in the played-out deals.
//
// P(move) ∝ exp(β[phase, stock] · logit(q) + w[phase] · g(move)): q = the network's value of the move from the mover's view
// (the same network the pilot plays with), g = a few plain features of the move (points, trumps, taking the trick, …).
// With w = 0 this is the network made noisy ("net-softmax"), the baseline the model has to beat on matches it never saw.
// The opponent's hand before the stock is empty is not known: each move is scored on K hindsight worlds (study/deals.cjs)
// and the likelihood is the mean over them (the true hand is among the arrangements they are drawn from).
//   node study/human.cjs data data/matches.json out/rows.jsonl [--k 8 --shard i --of n --threads 4]
//   node study/human.cjs fit out/rows.jsonl out/model.json out/fit.json [--test 0.25]
// Logs print counts and log-likelihoods only.
const fs = require('fs'), path = require('path');
const {Worker, isMainThread, workerData, parentPort} = require('worker_threads');
const CORE = path.join(__dirname, '..', 'core');
const S = require(path.join(CORE, 'outputs/trio-agent/simulator.cjs'));
const N = require(path.join(CORE, 'work/neural-policy.cjs'));
const {resolveResponse} = require(path.join(CORE, 'outputs/trio-agent/response.cjs'));
const {playoutView, playoutStep} = require(path.join(CORE, 'work/arena-playout.cjs'));
const D = require('./deals.cjs');

const LEAD = ['cards', 'points', 'trumps', 'highPlain', 'allLow', 'trumpsLeft', 'pointsEarly', 'trumpsEarly'];
const ANSWER = ['takes', 'given', 'captured', 'trumps', 'trumpsLeft', 'takesEarly', 'takesLate', 'trumpsEarly'];
const bucket = stock => stock >= 12 ? 0 : stock > 0 ? 1 : 2;
const logit = q => { const p = Math.min(1 - 1e-3, Math.max(1e-3, q)); return Math.log(p / (1 - p)); };

// The plain features of a move from the mover's side.
function styleOf(state, player, action) {
  const t = state.trump, hand = state.hands[player], cards = action.cards, early = state.stock.length >= 12 ? 1 : 0;
  const pts = cards.reduce((s, c) => s + S.points(c), 0), trumps = cards.filter(c => c.endsWith(t)).length;
  const left = hand.filter(c => !cards.includes(c) && c.endsWith(t)).length;
  if (!state.table) {
    const highPlain = cards.filter(c => !c.endsWith(t) && S.points(c) >= 10).length;
    return [cards.length / 3, pts / 21, trumps / 2, highPlain / 2, cards.every(c => S.points(c) === 0) ? 1 : 0, left / 3, early * pts / 21, early * trumps / 2];
  }
  const lead = state.table.cards, r = resolveResponse({lead, response: cards, trump: t, site: state.site, action: 'play'});
  const takes = r.winner === 'leader' ? 0 : 1, leadPts = lead.reduce((s, c) => s + S.points(c), 0);
  const late = state.stock.length > 0 && state.stock.length < 12 ? 1 : 0;
  return [takes, takes ? 0 : pts / 21, takes ? (pts + leadPts) / 21 : 0, trumps / 2, left / 3, takes * early, takes * late, early * trumps / 2];
}

// One decision of the mover on one world: legal moves, the network's logits and the plain features.
function decisionRow(net, state, player, chosen) {
  const legal = S.legalActions(state, player).filter(a => a.cards);
  if (legal.some(a => !['lead', 'play'].includes(a.type))) return null;
  const c = legal.findIndex(a => D.sameSet(a.cards, chosen));
  if (c < 0 || legal.length < 2) return null;
  const view = playoutView(state, player);
  return {c, z: legal.map(a => +logit(net.predict(N.fastFeatures(view, {...a, player: 0}))).toFixed(4)), g: legal.map(a => styleOf(state, player, a).map(x => +x.toFixed(4)))};
}

// The opponent's moves of a deal, each on K hindsight worlds. A move between our decisions k and k+1 is reached by playing
// the recorded moves on a world drawn at k; his lead before our first decision by taking it back into his hand.
function dealRows(net, deal, K, rng) {
  const rows = [], me = deal.me, opp = 1 - me, {steps} = deal;
  const worldsAt = k => { const out = []; for (let i = 0; i < K; i++) { const w = D.hindsightWorld(deal, k, rng); if (w) out.push(w); } return out; };
  if (steps[0].o.phase === 'response') { // his first lead
    const ws = worldsAt(0).map(w => ({...w, hands: w.hands.map((h, p) => p === opp ? [...h, ...w.table.cards] : h.slice()), table: null, phase: 'lead', leader: opp}));
    const per = ws.map(w => decisionRow(net, w, opp, steps[0].lead)).filter(Boolean);
    if (per.length) rows.push({deal: `${deal.record}:${deal.round}`, record: deal.record, phase: 'lead', stock: steps[0].o.stockCount, worlds: per});
  }
  for (let k = 0; k < steps.length; k++) {
    const acts = D.actionsFrom(deal, k).filter(a => a.decision === k || (a.decision === k + 1 && a.before));
    const theirs = acts.filter(a => a.player === opp);
    if (!theirs.length) continue;
    const per = theirs.map(() => []);
    for (const w0 of worldsAt(k)) {
      let s = w0, t = 0;
      for (const a of acts) {
        if (a.player === opp) { const r = decisionRow(net, s, opp, a.cards); if (r) per[t].push({...r, stock: s.stock.length, phase: s.table ? 'response' : 'lead'}); t++; }
        s = playoutStep(s, {player: a.player, type: a.type, cards: a.cards});
        if (s.phase === 'finished') break;
      }
    }
    per.forEach(list => { if (list.length) rows.push({deal: `${deal.record}:${deal.round}`, record: deal.record, phase: list[0].phase, stock: list[0].stock,
      worlds: list.map(({c, z, g}) => ({c, z, g}))}); });
  }
  return rows;
}

// Scores of one world's moves, the log of the chosen move's probability and its gradient.
function scores(m, phase, stock, z, g) {
  const b = m.beta[phase === 'lead' ? 0 : 1][bucket(stock)], w = m.w[phase === 'lead' ? 0 : 1];
  return z.map((zi, i) => b * zi + g[i].reduce((s, x, k) => s + w[k] * x, 0));
}
const softmax = v => { const mx = Math.max(...v), e = v.map(x => Math.exp(x - mx)), s = e.reduce((a, b) => a + b, 0); return e.map(x => x / s); };

// Mean log-likelihood of rows (log of the mean over worlds of P(chosen)), and its gradient.
function loglik(m, rows, grad = false) {
  let ll = 0;
  const gB = [[0, 0, 0], [0, 0, 0]], gW = [m.w[0].map(() => 0), m.w[1].map(() => 0)];
  for (const r of rows) {
    const ph = r.phase === 'lead' ? 0 : 1, bk = bucket(r.stock);
    const per = r.worlds.map(x => { const p = softmax(scores(m, r.phase, r.stock, x.z, x.g)); return {p, x}; });
    const lik = per.map(({p, x}) => p[x.c]), mean = lik.reduce((a, b) => a + b, 0) / lik.length;
    ll += Math.log(Math.max(mean, 1e-12));
    if (!grad) continue;
    per.forEach(({p, x}, k) => {
      const wt = lik[k] / Math.max(mean * lik.length, 1e-300);
      // d log p_c = feature_c - sum_i p_i feature_i
      const ez = x.z.reduce((s, zi, i) => s + p[i] * zi, 0);
      gB[ph][bk] += wt * (x.z[x.c] - ez);
      for (let f = 0; f < gW[ph].length; f++) gW[ph][f] += wt * (x.g[x.c][f] - x.g.reduce((s, gi, i) => s + p[i] * gi[f], 0));
    });
  }
  return {ll: ll / rows.length, gB, gW};
}

function fit(rows, {styles = true, epochs = 300, rate = 0.05, l2 = 1e-3} = {}) {
  const m = {format: 'people-softmax-v1', lead: LEAD, answer: ANSWER, beta: [[1, 1, 1], [1, 1, 1]], w: [LEAD.map(() => 0), ANSWER.map(() => 0)]};
  const mo = {b: [[0, 0, 0], [0, 0, 0]], w: [LEAD.map(() => 0), ANSWER.map(() => 0)]}, ve = JSON.parse(JSON.stringify(mo));
  for (let e = 1; e <= epochs; e++) {
    const {gB, gW} = loglik(m, rows, true), n = rows.length;
    const step = (val, g, i, j, key) => { // Adam on the mean log-likelihood minus an L2 penalty
      const gr = g / n - l2 * val;
      mo[key][i][j] = .9 * mo[key][i][j] + .1 * gr; ve[key][i][j] = .999 * ve[key][i][j] + .001 * gr * gr;
      const mh = mo[key][i][j] / (1 - .9 ** e), vh = ve[key][i][j] / (1 - .999 ** e);
      return val + rate * mh / (Math.sqrt(vh) + 1e-8);
    };
    for (let i = 0; i < 2; i++) for (let j = 0; j < 3; j++) m.beta[i][j] = step(m.beta[i][j], gB[i][j], i, j, 'b');
    if (styles) for (let i = 0; i < 2; i++) for (let j = 0; j < m.w[i].length; j++) m.w[i][j] = step(m.w[i][j], gW[i][j], i, j, 'w');
  }
  m.beta = m.beta.map(r => r.map(x => +x.toFixed(5)));
  m.w = m.w.map(r => r.map(x => +x.toFixed(5)));
  return m;
}

// The play-out policy of the model: a move drawn from P(move), with a random number taken from the state itself, so the
// same position gets the same move on every candidate of a comparison (paired play-outs). Combinations: the pilot's policy.
function policy(model, pilot) {
  const net = N.compile(model.network ?? JSON.parse(fs.readFileSync(path.join(CORE, 'outputs/arena-qnet/qnet.folded.json'), 'utf8')));
  return (state, player) => {
    const legal = S.legalActions(state, player).filter(a => a.cards);
    if (legal.length < 2 || legal.some(a => !['lead', 'play'].includes(a.type))) return pilot(state, player);
    const view = playoutView(state, player);
    const z = legal.map(a => logit(net.predict(N.fastFeatures(view, {...a, player: 0}))));
    const g = legal.map(a => styleOf(state, player, a));
    const p = softmax(scores(model, state.table ? 'response' : 'lead', state.stock.length, z, g));
    let h = 2166136261;
    const key = JSON.stringify([state.hands, state.table?.cards ?? null, state.scores, state.stock.length]);
    for (let i = 0; i < key.length; i++) h = Math.imul(h ^ key.charCodeAt(i), 16777619) >>> 0;
    let u = h / 4294967296, i = 0;
    while (i < p.length - 1 && u >= p[i]) { u -= p[i]; i++; }
    return {...legal[i], player: 0};
  };
}

function arg(name, fallback) { const i = process.argv.indexOf('--' + name); return i > 0 ? process.argv[i + 1] : fallback; }

if (!isMainThread && workerData?.role === 'people-rows') {
  const {dealsJson, K} = workerData;
  const net = N.compile(JSON.parse(fs.readFileSync(path.join(CORE, 'outputs/arena-qnet/qnet.folded.json'), 'utf8')));
  for (const d of JSON.parse(dealsJson)) {
    const key = `${d.record}:${d.round}:people`; let h = 2166136261; for (let i = 0; i < key.length; i++) h = Math.imul(h ^ key.charCodeAt(i), 16777619) >>> 0;
    const rng = S.random(h);
    for (const r of dealRows(net, d, K, rng)) parentPort.postMessage(r);
  }
  parentPort.postMessage({done: true});
} else if (require.main === module) {
  const [cmd, a1, a2, a3] = process.argv.slice(2);
  if (cmd === 'data') {
    const {usableDeals} = require('./autopsy.cjs');
    const K = Number(arg('k', 8)), shard = Number(arg('shard', 0)), of = Number(arg('of', 1)), threads = Number(arg('threads', 4));
    const {deals} = usableDeals(JSON.parse(fs.readFileSync(a1, 'utf8')));
    const mine = deals.filter((_, i) => i % of === shard), out = fs.createWriteStream(a2), t0 = Date.now();
    let n = 0;
    Promise.all(Array.from({length: threads}, (_, w) => new Promise((resolve, reject) => {
      const worker = new Worker(__filename, {workerData: {role: 'people-rows', dealsJson: JSON.stringify(mine.filter((_, i) => i % threads === w)), K}});
      worker.on('message', m => { if (m.done) return; out.write(JSON.stringify(m) + '\n'); n++; });
      worker.on('error', reject); worker.on('exit', c => c ? reject(Error('exit ' + c)) : resolve());
    }))).then(() => { out.end(); console.log(JSON.stringify({deals: mine.length, rows: n, minutes: +((Date.now() - t0) / 60000).toFixed(2)})); },
      e => { console.error(e.message); process.exit(1); });
  } else if (cmd === 'fit') {
    // Split by record, in time order (record numbers follow the start of the match): the last share is the test set.
    const rows = fs.readFileSync(a1, 'utf8').trim().split('\n').map(JSON.parse);
    const recs = [...new Set(rows.map(r => r.record))].sort((a, b) => Number(a.slice(1)) - Number(b.slice(1)));
    const cut = Math.floor(recs.length * (1 - Number(arg('test', 0.25)))), testSet = new Set(recs.slice(cut));
    const train = rows.filter(r => !testSet.has(r.record)), test = rows.filter(r => testSet.has(r.record));
    const full = fit(train), base = fit(train, {styles: false});
    const uniform = rs => rs.reduce((s, r) => s - Math.log(r.worlds[0].z.length), 0) / rs.length;
    // per-record differences for a bootstrap interval (records resampled, 10 000 times, seed 20261211)
    const perRecord = (m) => { const a = new Map(); for (const r of test) { const v = loglik(m, [r]).ll; const x = a.get(r.record) || [0, 0]; x[0] += v; x[1]++; a.set(r.record, x); } return a; };
    const pf = perRecord(full), pb = perRecord(base), ids = [...pf.keys()];
    const R = S.random(20261211), boot = [];
    for (let b = 0; b < 10000; b++) { let s = 0, n = 0; for (let i = 0; i < ids.length; i++) { const id = ids[Math.floor(R() * ids.length)]; s += pf.get(id)[0] - pb.get(id)[0]; n += pf.get(id)[1]; } boot.push(s / n); }
    boot.sort((x, y) => x - y);
    const byPhase = (m, ph) => { const rs = test.filter(r => (r.phase === 'lead') === (ph === 'lead')); return rs.length ? +loglik(m, rs).ll.toFixed(4) : null; };
    const report = {rows: rows.length, trainRows: train.length, testRows: test.length, testRecords: testSet.size,
      test: {people: +loglik(full, test).ll.toFixed(4), netSoftmax: +loglik(base, test).ll.toFixed(4), uniform: +uniform(test).toFixed(4)},
      diff: {mean: +((loglik(full, test).ll - loglik(base, test).ll)).toFixed(4), lo: +boot[249].toFixed(4), hi: +boot[9749].toFixed(4)},
      leads: {people: byPhase(full, 'lead'), netSoftmax: byPhase(base, 'lead')}, answers: {people: byPhase(full, 'response'), netSoftmax: byPhase(base, 'response')},
      model: full, base};
    fs.writeFileSync(a2, JSON.stringify(full));
    fs.writeFileSync(a3, JSON.stringify(report, null, 1));
    console.log(JSON.stringify({rows: rows.length, test: report.test, diff: report.diff}));
  } else { console.error('usage: data <matches.json> <rows.jsonl> | fit <rows.jsonl> <model.json> <report.json>'); process.exit(2); }
}
module.exports = {styleOf, decisionRow, dealRows, loglik, fit, policy, scores, LEAD, ANSWER};
