'use strict';
// Hard positions with reference answers. A position = one of our recorded moves with 2+ ordinary legal moves, cards still in
// the stock (stock 0 is perfect information and solved exactly by the core), in a deal we lost or drew. The reference answer
// = play-outs of every legal move on W common worlds with their own seed salt (no time limit: the same numbers on every machine).
//   node study/hardset.cjs extract data/matches.json out/positions.json [--all-deals] [--only m0001,m0002]
//   node study/hardset.cjs reference out/positions.json out/ref.jsonl --worlds 4096 [--salt n] [--shard 0 --of 1] [--threads 4] [--every 1] [--people]
// --people: the opponent inside the play-outs moves by the model of people of 0.2.74 (core-0274/work/arena-people.cjs), our side
// keeps the play-out policy, as the 0.2.74 page checks its moves (review of 12.12.2026).
// Logs print counts and timings only, never positions.
const fs = require('fs'), path = require('path'), crypto = require('crypto');
const {Worker, isMainThread, workerData, parentPort} = require('worker_threads');
const CORE = path.join(__dirname, '..', 'core');
const S = require(path.join(CORE, 'outputs/trio-agent/simulator.cjs'));
const {classifyHand} = require(path.join(CORE, 'outputs/trio-agent/combinations.cjs'));
const REF_SALT = 0x5e7f1; // not the live salt (0x251): the reference worlds are not the worlds the live move was chosen on
const same = (a, b) => a.length === b.length && a.every(c => b.includes(c));

function legalOf(o) {
  if (classifyHand(o.hand, o.trump)) return []; // five-card combinations have their own rules (one forced move or a weighed option)
  return S.legalActions({...o, hands: [o.hand, Array(o.opponentCount)], value: {agreed: 6}}, 0).filter(a => ['lead', 'play'].includes(a.type));
}

// options (series review): allDeals = also deals we won; only = a set of record ids to keep (others are skipped).
function extract(matches, {allDeals = false, only = null} = {}) {
  if (only) matches = matches.filter(m => only.has(m.id));
  const positions = [], n = {matches: matches.length, deals: 0, lostOrDrawn: 0, ambiguous: 0, moves: 0, stockZero: 0, single: 0, combination: 0,
    notLegal: 0, duplicates: 0};
  for (const m of matches) {
    const results = new Map();
    for (const e of m.events) if (e.type === 'hand-result' && e.round != null) {
      const r = results.get(e.round);
      results.set(e.round, r === undefined || r === e.result ? e.result : 'ambiguous');
    }
    n.deals += results.size;
    n.lostOrDrawn += [...results.values()].filter(r => r === 'loss' || r === 'draw').length;
    const seen = new Set();
    m.events.forEach((e, i) => {
      if (e.type !== 'move' || !e.observation || !Array.isArray(e.action?.cards)) return;
      const r = results.get(e.round);
      if (r === 'ambiguous') { n.ambiguous++; return; }
      if (!allDeals && r !== 'loss' && r !== 'draw') return;
      n.moves++;
      const o = e.observation;
      if (!(o.stockCount > 0)) { n.stockZero++; return; }
      const key = JSON.stringify([e.round, o, e.action.cards]);
      if (seen.has(key)) { n.duplicates++; return; }
      seen.add(key);
      if (o.hand?.length === 5 && classifyHand(o.hand, o.trump)) { n.combination++; return; }
      const legal = legalOf(o);
      if (legal.length < 2) { n.single++; return; }
      const played = legal.findIndex(a => same(a.cards, e.action.cards));
      if (played < 0) { n.notLegal++; return; }
      positions.push({id: `${m.id}:${i}`, version: e.policy?.extension ?? null, method: e.decision?.method ?? null, result: r,
        phase: o.phase, stock: o.stockCount, legal, played, observation: o});
    });
  }
  n.positions = positions.length;
  const by = f => positions.reduce((s, p) => (s[f(p)] = (s[f(p)] || 0) + 1, s), {});
  return {positions, counts: {...n, byPhase: by(p => p.phase), byMethod: by(p => p.method), byResult: by(p => p.result),
    byLegal: by(p => p.legal.length > 9 ? '10+' : String(p.legal.length)), byStock: by(p => p.stock > 12 ? '13+' : p.stock > 6 ? '7-12' : '1-6')}};
}

// One position: play-outs of every legal move on the same worlds. Returns the means and, for every move, the paired standard
// error of (best - move), the quantity a lost chance is measured in.
function reference(p, policy, P, worlds, seedSalt = REF_SALT) {
  const t = Date.now();
  const e = P.evaluateCandidates({...p.observation, value: {agreed: 1, lastProposer: null, pending: null}}, p.legal, policy,
    {maxMs: Infinity, minWorlds: 1, maxWorlds: worlds, seedSalt});
  if (e.status !== 'estimated') return {id: p.id, status: e.status, reason: e.reason ?? null, ms: Date.now() - t};
  const best = e.means.indexOf(Math.max(...e.means)), k = e.evidence.length;
  const se = p.legal.map((_, i) => {
    const d = e.evidence.map(w => w[best] - w[i]), m = d.reduce((s, x) => s + x, 0) / k;
    return Math.sqrt(d.reduce((s, x) => s + (x - m) ** 2, 0) / (k - 1) / k);
  });
  return {id: p.id, status: e.status, worlds: e.worlds, rejected: e.rejected, means: e.means, pointMeans: e.pointMeans, best, se, ms: Date.now() - t};
}

function strArg(name, fallback) { const i = process.argv.indexOf('--' + name); return i > 0 ? String(process.argv[i + 1]) : fallback; }
function arg(name, fallback) { const i = process.argv.indexOf('--' + name); return i > 0 ? Number(process.argv[i + 1]) : fallback; }

if (!isMainThread) {
  const B = require(path.join(CORE, 'work/arena-browser.cjs')), P = require(path.join(CORE, 'work/arena-playout.cjs'));
  const net = JSON.parse(fs.readFileSync(path.join(CORE, 'outputs/arena-qnet/qnet.folded.json'), 'utf8')), policy = B.playoutPolicy(net);
  const Pp = workerData.people ? require(path.join(__dirname, '..', 'core-0274', 'work', 'arena-people.cjs')) : null, person = Pp?.people(net, policy);
  for (const p of workerData.positions)
    parentPort.postMessage(reference(p, Pp ? Pp.twoSided(policy, person, p.observation.player) : policy, P, workerData.worlds, workerData.salt));
} else if (require.main === module) {
  const [cmd, input, output] = process.argv.slice(2);
  if (cmd === 'extract') {
    const onlyList = strArg('only', '');
    const {positions, counts} = extract(JSON.parse(fs.readFileSync(input, 'utf8')), {allDeals: process.argv.includes('--all-deals'),
      only: onlyList ? new Set(onlyList.split(',')) : null});
    fs.mkdirSync(path.dirname(output), {recursive: true});
    fs.writeFileSync(output, JSON.stringify(positions));
    console.log(JSON.stringify(counts));
  } else if (cmd === 'reference') {
    const salt = arg('salt', REF_SALT), worlds = arg('worlds', 4096), shard = arg('shard', 0), of = arg('of', 1), threads = arg('threads', 4), every = arg('every', 1);
    const all = JSON.parse(fs.readFileSync(input, 'utf8'));
    const mine = all.filter((_, i) => i % every === 0).filter((_, i) => i % of === shard);
    const results = new Map(), started = Date.now();
    let done = 0;
    const runs = Array.from({length: threads}, (_, w) => new Promise((resolve, reject) => {
      const worker = new Worker(__filename, {workerData: {worlds, salt, people: process.argv.includes('--people'), positions: mine.filter((_, i) => i % threads === w)}});
      worker.on('message', r => {
        results.set(r.id, r);
        if (++done % 25 === 0 || done === mine.length) console.log(`${done}/${mine.length} positions, ${((Date.now() - started) / 60000).toFixed(1)} min`);
      });
      worker.on('error', reject);
      worker.on('exit', code => code ? reject(Error('worker exit ' + code)) : resolve());
    }));
    Promise.all(runs).then(() => {
      const rows = mine.map(p => results.get(p.id));
      fs.mkdirSync(path.dirname(output), {recursive: true});
      fs.writeFileSync(output, rows.map(r => JSON.stringify(r)).join('\n') + '\n');
      const h = crypto.createHash('sha256');
      for (const r of rows) h.update(JSON.stringify([r.id, r.status, r.worlds, r.means, r.pointMeans]));
      const ms = rows.map(r => r.ms).sort((a, b) => a - b), q = x => ms[Math.min(ms.length - 1, Math.floor(x * ms.length))];
      const byLegal = {};
      mine.forEach((p, i) => { const k = p.legal.length; (byLegal[k] ||= []).push(rows[i].ms); });
      console.log(JSON.stringify({positions: rows.length, salt, people: process.argv.includes('--people'), estimated: rows.filter(r => r.status === 'estimated').length, worlds,
        wallMin: +((Date.now() - started) / 60000).toFixed(2), threads, msMedian: q(.5), msP90: q(.9), msMax: ms.at(-1),
        msPerLegalMedian: Object.fromEntries(Object.entries(byLegal).map(([k, v]) => [k, v.sort((a, b) => a - b)[v.length >> 1]])),
        hash: h.digest('hex'), node: process.version, arch: process.arch}));
    }, error => { console.error(error.message); process.exit(1); });
  } else {
    console.error('usage: extract <matches.json> <positions.json> [--all-deals --only m1,m2] | reference <positions.json> <out.jsonl> [--worlds W --salt s --shard i --of n --threads k --every m]');
    process.exit(2);
  }
}

module.exports = {extract, legalOf, reference, REF_SALT};
