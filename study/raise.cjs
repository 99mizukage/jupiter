'use strict';
// The opponent's raise as information about his cards (idea 2 of 11.12.2026).
//
// fit:   at each of the opponent's answers to our lead in the played-out deals (hindsight worlds, study/deals.cjs) his strength
//        s = the highest network value over his legal answers, seen from his side; label = he raised before answering.
//        P(raise | s, stock) is a logistic model fitted on the earlier 75 % of the records (latent hand: the likelihood is the
//        mean over K worlds).
// calib: at each raise of his after our lead that we accepted, in the later 25 % of the records: W worlds drawn from our own
//        view (the pilot's sampler), our play-out result v on each, his strength s on each. Plain chance = mean v; weighted
//        chance = Σ P(raise|s)·v / Σ P(raise|s). The two are scored against the real deal result (log-loss and Brier).
//   node study/raise.cjs fit data/matches.json out/raise-model.json [--k 8]
//   node study/raise.cjs calib data/matches.json out/raise-model.json out/calib.jsonl [--worlds 512 --shard i --of n --threads 4]
//   node study/raise.cjs report out/calib.jsonl     (paired difference by record, 10 000 resamples, seed 20261211)
// Logs print counts only.
const fs = require('fs'), path = require('path');
const {Worker, isMainThread, workerData, parentPort} = require('worker_threads');
const CORE = path.join(__dirname, '..', 'core');
const S = require(path.join(CORE, 'outputs/trio-agent/simulator.cjs'));
const N = require(path.join(CORE, 'work/neural-policy.cjs'));
const P = require(path.join(CORE, 'work/arena-playout.cjs'));
const D = require('./deals.cjs');

const logit = q => { const p = Math.min(1 - 1e-3, Math.max(1e-3, q)); return Math.log(p / (1 - p)); };
const sig = x => 1 / (1 + Math.exp(-x));
const bucket = stock => stock >= 12 ? 0 : 1;
// his strength: the best network value over his legal moves, from his side
function strength(net, state, player) {
  const legal = S.legalActions(state, player).filter(a => a.cards);
  if (!legal.length) return null;
  const view = P.playoutView(state, player);
  return Math.max(...legal.map(a => logit(net.predict(N.fastFeatures(view, {...a, player: 0})))));
}
// did he raise between our move event i and the next move event of the same round?
function raisedAfter(events, i, round) {
  for (let j = i + 1; j < events.length; j++) {
    const e = events[j];
    if (e.round !== round) continue;
    if (e.type === 'move') return false;
    if (e.type === 'offer-observed') return true;
  }
  return false;
}
function acceptedAfter(events, i, round) {
  for (let j = i + 1; j < events.length; j++) {
    const e = events[j];
    if (e.round !== round) continue;
    if (e.type === 'move') return null;
    if (e.type === 'offer-response-sent') return e.action === 'accept';
  }
  return null;
}
const hash = s => { let n = 2166136261; for (let i = 0; i < s.length; i++) n = Math.imul(n ^ s.charCodeAt(i), 16777619) >>> 0; return n; };
const byTime = recs => [...recs].sort((a, b) => Number(a.id.slice(1)) - Number(b.id.slice(1)));

function fitRows(records, net, K) {
  const {usableDeals} = require('./autopsy.cjs');
  const {deals} = usableDeals(records), byId = new Map(records.map(r => [r.id, r])), rows = [];
  for (const d of deals) {
    const ev = byId.get(d.record).events, rng = S.random(hash(`${d.record}:${d.round}:raise`));
    d.steps.forEach((s, k) => {
      if (s.o.phase !== 'lead' || !(s.o.stockCount > 0)) return;
      const label = raisedAfter(ev, s.index, d.round) ? 1 : 0, ss = [];
      for (let t = 0; t < K; t++) {
        const w = D.hindsightWorld(d, k, rng);
        if (!w) continue;
        const after = P.playoutStep(w, {player: d.me, type: 'lead', cards: s.cards});
        const v = strength(net, after, 1 - d.me);
        if (v != null) ss.push(+v.toFixed(4));
      }
      if (ss.length) rows.push({record: d.record, stock: s.o.stockCount, label, s: ss});
    });
  }
  return rows;
}
// logistic a[b] + c[b]·s by bucket, latent s: maximise Σ log mean_k p_k(label)
function fitLogistic(rows, epochs = 400, rate = .05) {
  const m = {a: [-2, -2], c: [0, 0]}, mo = {a: [0, 0], c: [0, 0]}, ve = {a: [0, 0], c: [0, 0]};
  const ll = rows => rows.reduce((s, r) => { const b = bucket(r.stock), ps = r.s.map(x => sig(m.a[b] + m.c[b] * x)),
    l = ps.map(p => r.label ? p : 1 - p), mean = l.reduce((x, y) => x + y, 0) / l.length; return s + Math.log(Math.max(mean, 1e-12)); }, 0) / rows.length;
  for (let e = 1; e <= epochs; e++) {
    const g = {a: [0, 0], c: [0, 0]};
    for (const r of rows) {
      const b = bucket(r.stock), ps = r.s.map(x => sig(m.a[b] + m.c[b] * x)), l = ps.map(p => r.label ? p : 1 - p);
      const mean = l.reduce((x, y) => x + y, 0) / l.length;
      r.s.forEach((x, k) => { const wt = l[k] / (mean * l.length), d = (r.label - ps[k]) * wt; g.a[b] += d; g.c[b] += d * x; });
    }
    for (const key of ['a', 'c']) for (let b = 0; b < 2; b++) {
      const gr = g[key][b] / rows.length;
      mo[key][b] = .9 * mo[key][b] + .1 * gr; ve[key][b] = .999 * ve[key][b] + .001 * gr * gr;
      m[key][b] += rate * (mo[key][b] / (1 - .9 ** e)) / (Math.sqrt(ve[key][b] / (1 - .999 ** e)) + 1e-8);
    }
  }
  return {model: {format: 'raise-logistic-v1', a: m.a.map(x => +x.toFixed(5)), c: m.c.map(x => +x.toFixed(5))}, ll: ll(rows)};
}

// one accepted raise after our lead: plain and weighted chance on W worlds drawn from our view
function calibRow(net, pilot, model, rec, i, worlds) {
  const e = rec.events[i], o = e.observation;
  const view = {...o, phase: 'response', table: {player: o.player, cards: e.action.cards}, hand: o.hand.filter(c => !e.action.cards.includes(c)),
    leader: o.player, value: {agreed: 1, lastProposer: null, pending: null}};
  const rng = S.random(hash(`${rec.id}:${i}:calib`));
  let n = 0, sv = 0, sw = 0, swv = 0, tries = 0;
  const {sampleWorld} = require(path.join(CORE, 'outputs/trio-agent/midgame.cjs'));
  while (n < worlds && tries < 4 * worlds) {
    tries++;
    let w;
    try { w = sampleWorld(view, rng); } catch { return null; }
    const s = strength(net, w, 1 - o.player);
    const r = P.playout(w, o.player, pilot);
    if (!r || s == null) continue;
    const p = sig(model.a[bucket(o.stockCount)] + model.c[bucket(o.stockCount)] * s);
    n++; sv += r.win; sw += p; swv += p * r.win;
  }
  return n ? {plain: sv / n, weighted: swv / sw, worlds: n} : null;
}

function arg(name, fallback) { const i = process.argv.indexOf('--' + name); return i > 0 ? process.argv[i + 1] : fallback; }

if (!isMainThread && workerData?.role === 'raise-calib') {
  const {items, model, worlds} = workerData;
  const B = require(path.join(CORE, 'work/arena-browser.cjs'));
  const qnet = JSON.parse(fs.readFileSync(path.join(CORE, 'outputs/arena-qnet/qnet.folded.json'), 'utf8'));
  const net = N.compile(qnet), pilot = B.playoutPolicy(qnet);
  for (const it of items) { const r = calibRow(net, pilot, model, it.rec, it.i, worlds); if (r) parentPort.postMessage({record: it.rec.id, i: it.i, stock: it.stock, y: it.y, live: it.live, ...r}); }
  parentPort.postMessage({done: true});
} else if (require.main === module) {
  const cmd = process.argv[2];
  if (cmd === 'fit') {
    const records = byTime(JSON.parse(fs.readFileSync(process.argv[3], 'utf8'))), cut = Math.floor(records.length * .75);
    const net = N.compile(JSON.parse(fs.readFileSync(path.join(CORE, 'outputs/arena-qnet/qnet.folded.json'), 'utf8')));
    const rows = fitRows(records.slice(0, cut), net, Number(arg('k', 8)));
    const {model, ll} = fitLogistic(rows);
    fs.writeFileSync(process.argv[4], JSON.stringify({...model, trainRecords: cut, rows: rows.length, raises: rows.filter(r => r.label).length, ll: +ll.toFixed(5)}));
    console.log(JSON.stringify({rows: rows.length, raises: rows.filter(r => r.label).length}));
  } else if (cmd === 'calib') {
    const records = byTime(JSON.parse(fs.readFileSync(process.argv[3], 'utf8'))), cut = Math.floor(records.length * .75);
    const model = JSON.parse(fs.readFileSync(process.argv[4], 'utf8')), out = process.argv[5];
    const worlds = Number(arg('worlds', 512)), shard = Number(arg('shard', 0)), of = Number(arg('of', 1)), threads = Number(arg('threads', 4));
    const items = [];
    for (const rec of records.slice(cut)) {
      const res = new Map();
      for (const e of rec.events) if (e.type === 'hand-settlement' && e.result) res.set(e.round, e.result);
      for (const e of rec.events) if (e.type === 'hand-result' && !res.has(e.round) && ['win', 'loss', 'draw'].includes(e.result)) res.set(e.round, e.result);
      rec.events.forEach((e, i) => {
        if (e.type !== 'move' || e.observation?.phase !== 'lead' || !(e.observation.stockCount >= 2) || e.observation.stockCount % 2) return;
        if (!raisedAfter(rec.events, i, e.round) || acceptedAfter(rec.events, i, e.round) !== true) return;
        const r = res.get(e.round);
        if (!['win', 'loss', 'draw'].includes(r)) return;
        items.push({rec: {id: rec.id, events: rec.events.slice(0, i + 1)}, i, stock: e.observation.stockCount, y: r === 'win' ? 1 : r === 'draw' ? .5 : 0,
          live: e.decision?.winChance?.chance ?? null});
      });
    }
    const mine = items.filter((_, k) => k % of === shard), ws = fs.createWriteStream(out);
    console.log(JSON.stringify({positions: items.length, shard: mine.length}));
    Promise.all(Array.from({length: threads}, (_, w) => new Promise((resolve, reject) => {
      const worker = new Worker(__filename, {workerData: {role: 'raise-calib', items: mine.filter((_, k) => k % threads === w), model, worlds}});
      worker.on('message', m => { if (m.done) return; ws.write(JSON.stringify(m) + '\n'); });
      worker.on('error', reject); worker.on('exit', c => c ? reject(Error('exit ' + c)) : resolve());
    }))).then(() => { ws.end(); console.log('done'); }, e => { console.error(e.message); process.exit(1); });
  } else if (cmd === 'report') {
    const rows = fs.readFileSync(process.argv[3], 'utf8').trim().split('\n').map(JSON.parse);
    const clip = p => Math.min(1 - 1e-3, Math.max(1e-3, p));
    const ll = (p, y) => -(y * Math.log(clip(p)) + (1 - y) * Math.log(1 - clip(p))), br = (p, y) => (p - y) ** 2;
    const by = new Map();
    for (const r of rows) { const x = by.get(r.record) || {dl: 0, db: 0, n: 0}; x.dl += ll(r.weighted, r.y) - ll(r.plain, r.y); x.db += br(r.weighted, r.y) - br(r.plain, r.y); x.n++; by.set(r.record, x); }
    const ids = [...by.keys()], R = S.random(20261211), bl = [], bb = [];
    for (let b = 0; b < 10000; b++) { let sl = 0, sb = 0, n = 0; for (let k = 0; k < ids.length; k++) { const x = by.get(ids[Math.floor(R() * ids.length)]); sl += x.dl; sb += x.db; n += x.n; } bl.push(sl / n); bb.push(sb / n); }
    bl.sort((a, b) => a - b); bb.sort((a, b) => a - b);
    const mean = f => rows.reduce((s, r) => s + f(r), 0) / rows.length;
    console.log(JSON.stringify({positions: rows.length, records: ids.length, won: +mean(r => r.y).toFixed(4), plain: +mean(r => r.plain).toFixed(4), weighted: +mean(r => r.weighted).toFixed(4),
      logloss: {plain: +mean(r => ll(r.plain, r.y)).toFixed(4), weighted: +mean(r => ll(r.weighted, r.y)).toFixed(4), diff: +mean(r => ll(r.weighted, r.y) - ll(r.plain, r.y)).toFixed(4), lo: +bl[249].toFixed(4), hi: +bl[9749].toFixed(4)},
      brier: {plain: +mean(r => br(r.plain, r.y)).toFixed(4), weighted: +mean(r => br(r.weighted, r.y)).toFixed(4), lo: +bb[249].toFixed(4), hi: +bb[9749].toFixed(4)}}, null, 1));
  } else { console.error('usage: fit | calib | report'); process.exit(2); }
}
module.exports = {strength, fitLogistic, calibRow};
