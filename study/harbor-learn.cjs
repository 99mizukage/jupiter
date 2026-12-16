'use strict';
// 16.12.2026 (step 5 of the owner's plan): a network that plays by harbor rules while the stock lasts — the answerer may beat a lead
// or give any set, a beating one too. Self-play: the two seats move by argmax of the learner's network over the harbor legal moves
// (5 % random moves for exploration); each move with 2+ options while the stock lasts becomes a row in the learner's 42-byte layout
// (study/learner.py, study/exploit.cjs) labelled with that seat's deal value: the exact value of the empty-stock end by harbor rules
// (harbor-endgame-fast solveTail; an end with a quintet as harbor-give specialEnd). The network inputs already one-hot the move type
// (lead/play/beat/give/quintet/accept): the core's network never saw beat or give, its start copy scores the two like its 'play'.
// The reference player (eval) is the core's network as the core plays now: a beating set always beats, a set that does not beat is
// given, each scored as 'play'.
//   node study/harbor-learn.cjs init <core-model.json> <out.json>            the start model: beat and give inputs = the play input
//   node study/harbor-learn.cjs gen <M.json> <out.bin> --from S --seeds n [--threads k --eps 0.05]
//   node study/harbor-learn.cjs eval <M.json> --from S --seeds n [--threads k --reference core-model.json]
//   node study/harbor-learn.cjs check <M.json> <rows.bin> <check.json>
const {Worker, isMainThread, workerData, parentPort} = require('worker_threads');
const fs = require('fs'), path = require('path');
const CORE = path.join(__dirname, '..', 'core-harbor-077');
const S = require(path.join(CORE, 'outputs/trio-agent/simulator.cjs'));
const {classifyHand} = require(path.join(CORE, 'outputs/trio-agent/combinations.cjs'));
const {cover} = require(path.join(CORE, 'outputs/trio-agent/quintet.cjs'));
const N = require(path.join(CORE, 'work/neural-policy.cjs'));
const {playoutView} = require(path.join(CORE, 'work/arena-playout.cjs'));
const {solveTail} = require(path.join(CORE, 'work/harbor-endgame-fast.cjs'));
const {specialEnd} = require(path.join(CORE, 'work/harbor-give.cjs'));
const {pack, unpack, ROW} = require('./exploit.cjs');
const TYPES = ['lead', 'play', 'beat', 'give', 'quintet', 'accept'], PLAY = 216 + 4 + 8 + 1; // input index of the 'play' type

// The value of an empty-stock state for seat `me` (1 win, 0.5 draw, 0 loss), or null.
function endValue(state, me) {
  const t = solveTail(state, me);
  if (t.status === 'exact') return (t.outcome + 1) / 2;
  if (t.reason !== 'special-priority') return null;
  const v = specialEnd(state);
  return v ? ((me === 0 ? v[0] : -v[0]) + 1) / 2 : null;
}
const harborLegal = (state, player) => S.legalActions(state, player).filter(a => a.cards && a.type !== 'quintet').map(a => ({...a, player: 0}));
// The learner's move: argmax over every harbor move; on equal scores a beat comes before a give of the same cards.
function learnerMove(net, state, player, eps, rng) {
  const legal = harborLegal(state, player).sort((a, b) => Number(a.type === 'give') - Number(b.type === 'give'));
  const view = playoutView(state, player);
  if (legal.length > 1 && rng && rng() < eps) return {action: legal[Math.floor(rng() * legal.length)], view, options: legal.length};
  let best = 0, top = -Infinity;
  legal.forEach((a, i) => { const v = net.predict(N.fastFeatures(view, a)); if (v > top) { top = v; best = i; } });
  return {action: legal[best], view, options: legal.length};
}
// The reference: the core's network as the core plays now (a beating set beats, a non-beating set is given, each scored as 'play').
function referenceMove(net, state, player) {
  const view = playoutView(state, player), table = state.table?.cards;
  const legal = harborLegal(state, player).filter(a => !table || (a.type === 'beat') === (cover(table, a.cards, state.trump) !== null));
  let best = 0, top = -Infinity;
  legal.forEach((a, i) => { const v = net.predict(N.fastFeatures(view, table ? {...a, type: 'play'} : a)); if (v > top) { top = v; best = i; } });
  return legal[best];
}
// One deal. seats: [policy0, policy1], each (state, player) -> {action, view?, options?}. Returns the value for seat 0 and the rows of
// the seats that record (record[p]: true).
function deal(seed, seats, record) {
  let state = S.createDeal({seed, site: 'harbor', leader: seed & 1});
  const rows = [[], []], rng = S.random(seed ^ 0x51ed);
  for (let n = 0; n < 400; n++) {
    if (state.phase === 'finished') { const w = state.result.winner; return {value: w === null ? 0.5 : Number(w === 0), rows}; }
    if (state.phase === 'unresolved') return {value: null, rows};
    if (state.hands.some(h => classifyHand(h, state.trump) === 'quintet')) { state = S.advance({...state, events: []}, ['simple', 'simple'], rng); continue; }
    if (!state.stock.length && state.phase === 'lead') { const v = endValue(state, 0); if (v !== null) return {value: v, rows}; }
    const player = state.table ? 1 - state.table.player : state.leader;
    const m = seats[player](state, player);
    if (record[player] && m.options > 1 && state.stock.length) rows[player].push(N.fastFeatures(m.view, m.action));
    state = S.step({...state, events: []}, {...m.action, player});
  }
  throw Error('deal did not end');
}
function arg(name, fallback) { const i = process.argv.indexOf('--' + name); return i > 0 ? process.argv[i + 1] : fallback; }

if (!isMainThread && workerData?.role === 'harbor-learn') { // the role keeps study/exploit.cjs (required for pack/unpack) out of its own worker branch
  const {model, reference, seeds, eps, gen} = workerData;
  const net = N.compile(model), ref = N.compile(reference);
  const chunks = [], values = [];
  let sum = 0, deals = 0, skipped = 0, rowsN = 0;
  for (const seed of seeds) {
    const rng = S.random(seed * 2 + 0x5eed);
    if (gen) { // self-play, the two seats learn
      const me = (state, player) => learnerMove(net, state, player, eps, rng);
      const r = deal(seed, [me, me], [true, true]);
      if (r.value === null) { skipped++; continue; }
      deals++;
      const buf = new Uint8Array((r.rows[0].length + r.rows[1].length) * ROW);
      let k = 0;
      for (const p of [0, 1]) for (const x of r.rows[p]) pack(buf, (k++) * ROW, x, p === 0 ? r.value : 1 - r.value);
      chunks.push(buf); rowsN += k;
    } else for (const seat of [0, 1]) { // the learner in either seat against the reference, no exploration
      const me = (state, player) => learnerMove(net, state, player, 0, null), other = (state, player) => ({action: referenceMove(ref, state, player)});
      const r = deal(seed, seat === 0 ? [me, other] : [other, me], [false, false]);
      if (r.value === null) { skipped++; continue; }
      const v = seat === 0 ? r.value : 1 - r.value;
      sum += v; deals++; values.push([seed, seat, v]);
    }
  }
  parentPort.postMessage({sum, deals, skipped, rows: rowsN, data: gen ? Buffer.concat(chunks) : null, values});
} else if (require.main === module) {
  const cmd = process.argv[2];
  if (cmd === 'init') {
    // beat and give start as the core's 'play': the start model plays exactly as the core's network
    const m = JSON.parse(fs.readFileSync(process.argv[3], 'utf8')), w = m.layers[0].weights;
    for (const row of w) { row[PLAY + 1] = row[PLAY]; row[PLAY + 2] = row[PLAY]; }
    fs.writeFileSync(process.argv[4], JSON.stringify({...m, training: {run: 'harbor-learn', init: 'beat and give inputs copied from play'}}));
    console.log(JSON.stringify({init: process.argv[4], playInput: PLAY, types: TYPES}));
  } else if (cmd === 'gen' || cmd === 'eval') {
    const gen = cmd === 'gen', model = JSON.parse(fs.readFileSync(process.argv[3], 'utf8')), out = gen ? process.argv[4] : null;
    const from = Number(arg('from')), count = Number(arg('seeds')), threads = Number(arg('threads', 4)), eps = Number(arg('eps', 0.05));
    const reference = JSON.parse(fs.readFileSync(arg('reference', path.join(CORE, 'outputs/arena-qnet/qnet.folded.json')), 'utf8'));
    if (!(from >= 1 && count >= 1 && from + count <= 2e9) || (gen && !out)) { console.error('bad arguments'); process.exit(2); }
    const seeds = Array.from({length: count}, (_, i) => from + i), t0 = Date.now();
    Promise.all(Array.from({length: threads}, (_, w) => new Promise((resolve, reject) => {
      const worker = new Worker(__filename, {workerData: {role: 'harbor-learn', model, reference, eps, gen, seeds: seeds.filter((_, i) => i % threads === w)}});
      worker.once('message', resolve); worker.once('error', reject);
    }))).then(parts => {
      const total = k => parts.reduce((s, p) => s + p[k], 0);
      if (gen) fs.writeFileSync(out, Buffer.concat(parts.map(p => p.data)));
      if (arg('values')) fs.writeFileSync(arg('values'), JSON.stringify(parts.flatMap(p => p.values).sort((a, b) => a[0] - b[0] || a[1] - b[1])));
      console.log(JSON.stringify({cmd, deals: total('deals'), value: gen ? undefined : +(total('sum') / total('deals')).toFixed(5), skipped: total('skipped'),
        rows: gen ? total('rows') : undefined, sec: Math.round((Date.now() - t0) / 1000)}));
    }, e => { console.error(e.message); process.exit(1); });
  } else if (cmd === 'check') {
    const model = JSON.parse(fs.readFileSync(process.argv[3], 'utf8')), rows = fs.readFileSync(process.argv[4]), want = JSON.parse(fs.readFileSync(process.argv[5], 'utf8'));
    let worst = 0;
    want.predictions.forEach((p, k) => { worst = Math.max(worst, Math.abs(N.predict(model, unpack(rows, (want.firstRow + k) * ROW)) - p)); });
    console.log(JSON.stringify({checked: want.predictions.length, maxDiff: worst}));
    if (!(worst <= 1e-9) || !want.predictions.length) process.exit(1);
  } else { console.error('usage: init | gen | eval | check (see the header)'); process.exit(2); }
}
module.exports = {learnerMove, referenceMove, deal, endValue};
