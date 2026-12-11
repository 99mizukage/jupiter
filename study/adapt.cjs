'use strict';
// In-match adaptation to the opponent (idea 5 of 11.12.2026): does a model of this match's opponent, adjusted on the first half
// of the match's deals, predict his moves in the second half better than the model of people as a whole?
// Rows and the population model come from the run of study/human.cjs (people-rows, human-model). Per match: δ = a scale of
// all β and offsets of six style weights (lead: cards, trumps, highPlain; answer: takes, given, trumps), fitted on the first
// half with a Gaussian prior (λ/2·|δ|²). λ is chosen among {1, 3, 10, 30} on the training matches (the earlier 75 %), then the
// later 25 % are scored once.
//   node study/adapt.cjs rows.jsonl model.json report.json
const fs = require('fs'), path = require('path');
const S = require(path.join(__dirname, '..', 'core/outputs/trio-agent/simulator.cjs'));
const H = require('./human.cjs');

const FREE = [[0, 0], [0, 2], [0, 3], [1, 0], [1, 1], [1, 3]]; // [phase (0 lead, 1 answer), feature index]
function adjusted(pop, d) {
  const m = {...pop, beta: pop.beta.map(r => r.map(b => b * (1 + d[0]))), w: pop.w.map(r => r.slice())};
  FREE.forEach(([ph, f], i) => { m.w[ph][f] += d[1 + i]; });
  return m;
}
function fitMatch(pop, rows, lambda, steps = 120, rate = .05) {
  const d = new Array(1 + FREE.length).fill(0), mo = d.slice(), ve = d.slice();
  for (let t = 1; t <= steps; t++) {
    const m = adjusted(pop, d), {gB, gW} = H.loglik(m, rows, true);
    const g = [0];
    for (let ph = 0; ph < 2; ph++) for (let b = 0; b < 3; b++) g[0] += gB[ph][b] * pop.beta[ph][b];
    FREE.forEach(([ph, f]) => g.push(gW[ph][f]));
    for (let i = 0; i < d.length; i++) {
      const gr = g[i] - lambda * d[i];
      mo[i] = .9 * mo[i] + .1 * gr; ve[i] = .999 * ve[i] + .001 * gr * gr;
      d[i] += rate * (mo[i] / (1 - .9 ** t)) / (Math.sqrt(ve[i] / (1 - .999 ** t)) + 1e-8);
    }
  }
  return d;
}
// per match: first half / second half of its deals (by round), matches with 4+ deals that have rows
function halves(rows) {
  const byRec = new Map();
  for (const r of rows) { if (!byRec.has(r.record)) byRec.set(r.record, []); byRec.get(r.record).push(r); }
  const out = [];
  for (const [rec, list] of byRec) {
    const rounds = [...new Set(list.map(r => Number(r.deal.split(':')[1])))].sort((a, b) => a - b);
    if (rounds.length < 4) continue;
    const cut = rounds[Math.floor(rounds.length / 2)];
    out.push({record: rec, first: list.filter(r => Number(r.deal.split(':')[1]) < cut), second: list.filter(r => Number(r.deal.split(':')[1]) >= cut)});
  }
  return out;
}
function score(pop, matches, lambda) {
  let a = 0, p = 0, n = 0;
  const per = [];
  for (const m of matches) {
    const d = fitMatch(pop, m.first, lambda), ad = H.loglik(adjusted(pop, d), m.second).ll, po = H.loglik(pop, m.second).ll;
    a += ad * m.second.length; p += po * m.second.length; n += m.second.length;
    per.push({record: m.record, n: m.second.length, diff: (ad - po) * m.second.length, d});
  }
  return {adapted: a / n, population: p / n, rows: n, per};
}

if (require.main === module) {
  const [rowsFile, modelFile, reportFile] = process.argv.slice(2);
  const rows = fs.readFileSync(rowsFile, 'utf8').trim().split('\n').map(JSON.parse);
  const pop = JSON.parse(fs.readFileSync(modelFile, 'utf8'));
  const recs = [...new Set(rows.map(r => r.record))].sort((a, b) => Number(a.slice(1)) - Number(b.slice(1)));
  const cut = Math.floor(recs.length * .75), testSet = new Set(recs.slice(cut));
  const all = halves(rows), train = all.filter(m => !testSet.has(m.record)), test = all.filter(m => testSet.has(m.record));
  const choose = [1, 3, 10, 30].map(l => ({lambda: l, ...score(pop, train, l)})).map(({per, ...x}) => x);
  const best = choose.reduce((a, b) => (b.adapted - b.population > a.adapted - a.population ? b : a));
  const res = score(pop, test, best.lambda);
  const R = S.random(20261211), boot = [];
  for (let b = 0; b < 10000; b++) { let s = 0, n = 0; for (let i = 0; i < res.per.length; i++) { const x = res.per[Math.floor(R() * res.per.length)]; s += x.diff; n += x.n; } boot.push(s / n); }
  boot.sort((x, y) => x - y);
  const report = {trainMatches: train.length, testMatches: test.length, lambdaChoice: choose, lambda: best.lambda,
    test: {adapted: +res.adapted.toFixed(5), population: +res.population.toFixed(5), diff: +(res.adapted - res.population).toFixed(5), lo: +boot[249].toFixed(5), hi: +boot[9749].toFixed(5), rows: res.rows},
    deltaMeans: res.per[0].d.map((_, i) => +(res.per.reduce((s, x) => s + x.d[i], 0) / res.per.length).toFixed(4)),
    deltaSd: res.per[0].d.map((_, i) => { const m = res.per.reduce((s, x) => s + x.d[i], 0) / res.per.length; return +Math.sqrt(res.per.reduce((s, x) => s + (x.d[i] - m) ** 2, 0) / res.per.length).toFixed(4); })};
  fs.writeFileSync(reportFile, JSON.stringify(report, null, 1));
  console.log(JSON.stringify({trainMatches: train.length, testMatches: test.length}));
}
module.exports = {adjusted, fitMatch, halves};
