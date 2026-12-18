'use strict';
// 14.12.2026: study/harbor-versus.cjs (13.12) against a fixed OPPONENT instead of a second version. The candidate side is the core of
// <cand-core>, with work/harbor-give.cjs when CAND_GIVE=1 (as the advisor plays). The opponent side is the core of <inc-core> without
// it, in one of two styles (OPP_STYLE):
//  - net: the core as it is (with cards in the stock it beats whenever its answer beats);
//  - harbor: the opponent the site's players show in the journal of 09-14.12.2026 (step A of the opponent study): with cards in the stock
//    (a) it keeps a suit it can still fill to five — 3+ cards of it in hand (OPP_COLLECT_MIN), the missing ones not seen yet and enough
//    draws left — by leaving out every move that plays that suit while another move remains (a quintet, or a trio in trumps);
//    (b) when its answer beats a lead of one card and the trick holds at most 4 points it gives it with probability 0.38 (15 of 40);
//  - lead4 (14.12.2026 evening, step M4): an opponent seen in one match of the journal led four cards of one suit 7 times in 11 deals
//    (the network about 0.2 a deal). With cards in the stock it keeps the non-trump suit it holds most of, from OPP_COLLECT_MIN cards,
//    whatever is still unseen, as (a) above; when it leads with 4 cards of that suit it leads them all; it gives as (b) above.
//    Rough calibration with the fast network on the two sides: 0.42 four-card leads and a quintet in 7.7 % of deals.
//  - let (15.12.2026, step V): the journal of 04-14.12 shows the site's players take our single non-trump lead of 6..K 46 % of the
//    time (267 leads) where the network would take 88 %. With cards in the stock, answering such a lead, this opponent plays without
//    beating in 48 % of cases (the core's move among the answers that do not beat; all answers when none is left). Nothing else changes.
// Two runs with the same seeds and the same opponent, one per version of the candidate, compare the versions against that opponent.
// Records add per match: the opponent's beating answers, gives and decisions spent collecting, and for each side the deals in which
// it held a quintet or a trio. Everything else as harbor-versus.cjs.
// Matches between two versions of the core (a port of the bench of 07.12.2026). Each group of 4 matches shares one seed:
// the two first leaders x the two seats, so luck of the deal cancels within a group. Match to 11 points, raises and answers by
// each side's own rules. Date.now in every worker thread is VIRTUAL: base + (this thread's CPU time) x R, R = (this thread's
// play-out speed on the 171 check positions) / 339 (one worker of the site's hidden page in Chromium). Each worker warms up
// WARMUP_SEC first and R is measured again before every deal, so a time budget buys the work it buys on the site whatever
// else runs on the machine. Each side gets its own think budget and parallel scale W (the hidden page's workers): the
// play-out check of a lead or plain answer counts 1 / W in the recorded site times. Matches go through one shared queue;
// block files (versus-block-<from>-<to>.json) are written when all matches of a block are in; progress files resume an
// interrupted run; a STOP file (last argument) stops handing out new matches. Real wall time is used only for matchSec.
// Usage: node study/versus.cjs <cand-core> <inc-core> <cand-model> <inc-model> <out-dir> <start> <groups-total> <block-groups> <workers> <cand-think-ms> <inc-think-ms> <cand-scale,inc-scale> [stop-file]
const { Worker, isMainThread, workerData, parentPort } = require('node:worker_threads');
const fs = require('node:fs');
const path = require('node:path');

const WARMUP_SEC = 60, CAL_WORLDS = 4;
const OPP_STYLE = process.env.OPP_STYLE || 'net', CAND_GIVE = process.env.CAND_GIVE === '1', COLLECT_MIN = Number(process.env.OPP_COLLECT_MIN || 3);
// 18.12.2026: OPP_LET_P sets the let style's share (default 0.48, the value of step V and of every run before this date).
const GIVE_P = 0.38, GIVE_MAX_POINTS = 4, SUITS = ['S', 'H', 'D', 'C'], LET_P = Number(process.env.OPP_LET_P || 0.48), CHEAP = new Set(['6', '7', '8', '9', 'J', 'Q', 'K']);
if (!['net', 'harbor', 'lead4', 'let'].includes(OPP_STYLE) || !(COLLECT_MIN >= 2 && COLLECT_MIN <= 4) || !(LET_P >= 0 && LET_P <= 1)) throw Error('OPP_STYLE net|harbor|lead4|let, OPP_COLLECT_MIN 2..4, OPP_LET_P 0..1');
// 18.12.2026, point 3b: RAISES=site — raises as the site's players and the advisor make them (default core: as every run before).
//  - The opponent, when the core does not raise, at agreed 1, stock >= 2 and five cards: raises with 1 / (1 + exp(-6 (v - t))), v = his
//    best move by the harbor network of RAISE_NET_CORE on his own cards, t 0.94 before his lead and 0.82 after ours (+ RAISE_SHIFT); fitted
//    on the advisor journal (his turns, 0.7.1+, 18.12). He accepts the candidate's x2 by chance with probability 0.5 (journal: 25 of 50).
//  - The candidate, as the advisor 0.7.2+: x2 by chance from 80 % (90 % at its 8+ match points) on the win chance of its chosen move,
//    when the core does not raise for an unproven outcome; answers every raise of his by the core's offer decision on the real position,
//    then the calibrated chance against the advisor's acceptLimit (match to 11), and accepts when a refusal loses the match.
// 19.12.2026, point 5b: CAND_EXTEND_MS (input extend) — the candidate core's setThinkExtension (extra time for its play-out check of
// leads and plain answers only, stopping as soon as the decision can no longer change); 0 = not called (every run before).
const CAND_EXTEND_MS = Number(process.env.CAND_EXTEND_MS || 0);
if (!(CAND_EXTEND_MS >= 0 && CAND_EXTEND_MS <= 20000)) throw Error('CAND_EXTEND_MS 0..20000');
const RAISES = process.env.RAISES || 'core', RAISE_SHIFT = Number(process.env.RAISE_SHIFT || 0), RAISE_T = { empty: 0.94 + RAISE_SHIFT, lead: 0.82 + RAISE_SHIFT };
if (!['core', 'site'].includes(RAISES) || !(Math.abs(RAISE_SHIFT) <= 0.5)) throw Error('RAISES core|site, RAISE_SHIFT -0.5..0.5');
let raiseNet = null;
function siteValue(state, player) {
  if (!raiseNet) {
    const root = path.resolve(process.env.RAISE_NET_CORE || 'core-harbor-cn'), N = require(path.join(root, 'work/neural-policy.cjs'));
    raiseNet = { N, P: require(path.join(root, 'work/arena-playout.cjs')), S: require(path.join(root, 'outputs/trio-agent/simulator.cjs')),
      net: N.compile(JSON.parse(fs.readFileSync(path.join(root, 'outputs/arena-qnet/harbor-net.json'), 'utf8'))) };
  }
  const { N, P, S, net } = raiseNet, view = P.playoutView(state, player);
  const legal = S.legalActions({ ...state, site: 'harbor' }, player).filter(a => a.cards && a.type !== 'quintet');
  return Math.max(...legal.map(a => net.predict(N.fastFeatures(view, { ...a, player: 0 }))));
}
// Copy of the advisor's acceptLimit (its raise file, 0.7.1+) for a match to 11: equal players, one point a deal.
const matchChances = new Map();
function matchChance(a, b) {
  if (a <= 0 || b <= 0) return a <= 0 ? 1 : 0;
  const key = a + '/' + b;
  if (!matchChances.has(key)) matchChances.set(key, (matchChance(a - 1, b) + matchChance(a, b - 1)) / 2);
  return matchChances.get(key);
}
function acceptLimit(score, agreed, offered) {
  const [a, b] = score.map(points => 11 - points), refused = matchChance(a, b - agreed), lost = matchChance(a, b - offered), won = matchChance(a - offered, b);
  return (refused - lost) / (won - lost) * (a > offered ? 0.8 : 1);
}
// The candidate's answer to a pending raise of the opponent, as the advisor's answerRaise (his turn: no observation, the table snapshot).
function siteAnswer(R, state, reply, player, matchScore) {
  const offered = state.value.pending.value, agreed = state.value.agreed, trace = {};
  const raw = { trump: state.trump, matchScore, openTrump: state.stock.length ? { image: '/' + state.openTrump.toLowerCase() + '.png' } : null };
  const cards = { valid: true, stock: state.stock.length, hand: state.hands[reply].map(code => ({ code })), opponentCount: state.hands[player].length,
    table: (state.table?.cards ?? []).map(code => ({ code, owner: state.table.player === reply ? 'player' : 'opponent' })), taken: [state.taken[reply], state.taken[player]] };
  let { action } = R.decideOffer(raw, cards, null, offered, ['accept', 'refuse'], trace, 99999, null);
  const chance = trace.offerRisk?.calibrated ? trace.offerRisk.estimate.calibratedChance : null;
  if (chance !== null) action = chance < acceptLimit(matchScore, agreed, offered) ? 'refuse' : 'accept';
  if (action !== 'refuse' || matchScore[1] + agreed >= 11) return 'accept';
  return 'refuse';
}
// Virtual clock of this thread: site milliseconds = thread CPU milliseconds x R (see the header).
const realNow = Date.now.bind(Date);
const CHROME_WORKER_WPS = 339;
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
function installClock() { Date.now = () => vBase + (cpuMs() - cBase) * RATE; }
function setRate(r) { const v = Date.now(); vBase = v; cBase = cpuMs(); RATE = r; }
function calibrate(root, model, maxWorlds) {
  const P = require(path.join(root, 'work/arena-playout.cjs')), B = require(path.join(root, 'work/arena-browser.cjs'));
  const policy = B.playoutPolicy(model);
  const positions = calibrate.positions || (calibrate.positions = JSON.parse(fs.readFileSync(path.join(__dirname, '..', 'check', 'positions.json'), 'utf8')));
  let worlds = 0; const c0 = cpuMs();
  for (const p of positions) worlds += P.evaluateCandidates({ ...p.observation, value: { agreed: 1, lastProposer: null, pending: null } }, p.legal, policy,
    { maxMs: Infinity, minWorlds: 1, maxWorlds }).worlds || 0;
  const wps = worlds / ((cpuMs() - c0) / 1000);
  return { wps: Math.round(wps * 10) / 10, R: wps / CHROME_WORKER_WPS };
}
function load(root, give) {
  const B = require(path.join(root, 'work/arena-browser.cjs')), G = require(path.join(root, 'work/harbor-give.cjs'));
  const pilot = { choose: B.chooseAction, playoutPolicy: B.playoutPolicy };
  return { base: B.chooseAction, chooseAction: give ? (m, o, l, t, opt) => G.chooseHarbor(pilot, m, o, l, t, opt) : B.chooseAction,
    adviseRaise: B.adviseRaise, chooseOfferResponse: B.chooseOfferResponse, proveOfferLoss: B.proveOfferLoss, decideOffer: B.decideOfferFromSnapshot, chanceRaise: B.chanceRaise };
}
const CLOCK_F = 1; let PARALLEL_W = [1, 1]; // 0 = candidate, 1 = incumbent
// Unchanged from the pilot except the beforeDeal hook (the clock re-calibration of change A), called before every deal.
// The suit the harbor-style opponent keeps: the most cards of one suit (3+), the missing ones neither in its hand nor seen, and enough
// draws left to fill five. The open trump still in the stock counts as obtainable. null: nothing to keep.
function collecting(state, player) {
  const hand = state.hands[player], seen = [...hand, ...state.taken.flat(), ...(state.table?.cards ?? [])], draws = Math.floor(state.stock.length / 2);
  let best = null;
  for (const suit of SUITS) {
    const k = hand.filter(c => c.endsWith(suit)).length, free = 9 - seen.filter(c => c.endsWith(suit)).length;
    if (k >= COLLECT_MIN && k < 5 && 5 - k <= Math.min(free, draws) && (!best || k > best.k)) best = { suit, k };
  }
  return best?.suit ?? null;
}
// lead4: the non-trump suit it holds most of, from COLLECT_MIN cards (no check that five can still come). null: nothing to keep.
function keeping(state, player) {
  const hand = state.hands[player], count = suit => hand.filter(c => c.endsWith(suit)).length;
  let best = null;
  for (const suit of SUITS) if (suit !== state.trump && count(suit) >= COLLECT_MIN && count(suit) < 5 && (!best || count(suit) > count(best))) best = suit;
  return best;
}
function playScenario(cand, inc, base, s, beforeDeal) {
  const S = require(path.join(base, 'outputs/trio-agent/simulator.cjs'));
  const M = require('./match.cjs');
  const { classifyHand } = require(path.join(base, 'outputs/trio-agent/combinations.cjs'));
  const { cover } = require(path.join(base, 'outputs/trio-agent/quintet.cjs'));
  const checks = [{}, {}];
  // 18.12.2026 records only (moves unchanged): take = the candidate's leads at stock >= 2, [count, taken by the opponent], by kind as in
  // the journal (one non-trump 6..K, one non-trump 10/A, 2..4 cards of one suit); lead4s = the opponent's leads of 4+ cards at stock >= 2;
  // raises / refused = per side (0 candidate, 1 opponent) offers made and offers refused.
  const opp = { style: OPP_STYLE, letP: LET_P, decisions: 0, collect: 0, beating: 0, gives: 0, quintet: [0, 0], trio: [0, 0], lead4: [0, 0], forced4: 0, let: 0,
    take: { cheap: [0, 0], high: [0, 0], multi: [0, 0] }, lead4s: 0, raises: [0, 0], refused: [0, 0], raisesMode: RAISES, site: [0, 0] }, giveRng = S.random(s.seed ^ 0x9e3779b9);
  const raiseRng = S.random(s.seed ^ 0x5eed5ca1); // RAISES=site only: his raise and his answer draws (the streams above stay as they were)
  const leadKind = (cards, trump) => cards.length === 1 ? (cards[0].endsWith(trump) ? null : CHEAP.has(cards[0].slice(0, -1)) ? 'cheap' : 'high')
    : cards.length <= 4 && cards.every(c => c.slice(-1) === cards[0].slice(-1)) ? 'multi' : null;
  const ctl = player => player === s.seat ? cand : inc;
  let match = M.createMatch({ seed: s.seed, firstLeader: s.firstLeader, site: 'harbor', target: 11 });
  const rng = S.random(s.seed ^ (s.firstLeader + 71331));
  const ms = [[], []], methods = [{}, {}], deals = { won: 0, lost: 0, drawn: 0 };
  while (match.round < 64) {
    beforeDeal();
    let state = S.createDeal(M.dealOptions(match));
    const held = [new Set(), new Set()];
    let pend = null; // kind of the candidate's lead waiting for the opponent's answer
    const mark = st => { for (const p of [0, 1]) { const kind = classifyHand(st.hands[p], st.trump); if (kind) held[p === s.seat ? 0 : 1].add(kind); } };
    while (!['finished', 'unresolved'].includes(state.phase)) {
      const player = state.table ? 1 - state.table.player : state.leader, C = ctl(player), who = player === s.seat ? 0 : 1;
      mark(state);
      if (state.hands.some(h => classifyHand(h, state.trump) === 'quintet')) { state = S.advance({ ...state, events: [] }, undefined, rng); continue; }
      const observation = S.observation(state, player), legal = S.legalActions(state, player);
      const t = Date.now();
      const canRaise = legal.some(a => a.type === 'raise'), site = RAISES === 'site', matchScore = [match.scores[player], match.scores[1 - player]];
      const coreRaise = canRaise ? C.adviseRaise(site ? { ...observation, matchScore } : observation, state.value, ['raise'], undefined) : null;
      let raiseBy = coreRaise?.action === 'raise' ? 'core' : null;
      if (!raiseBy && site && C === inc && canRaise && state.value.agreed === 1 && !state.value.pending && state.stock.length >= 2 && state.hands[player].length === 5 &&
          !classifyHand(state.hands[player], state.trump) && raiseRng() < 1 / (1 + Math.exp(-6 * (siteValue(state, player) - RAISE_T[state.table ? 'lead' : 'empty']))))
        raiseBy = 'site';
      if (raiseBy) {
        state = S.step({ ...state, events: [] }, { type: 'raise', player });
        const reply = 1 - player, R = ctl(reply);
        let refusal;
        if (site && R === cand) refusal = siteAnswer(R, state, reply, player, [match.scores[reply], match.scores[player]]) === 'refuse';
        else {
          const verdict = R.chooseOfferResponse(null, state.value.pending.value, ['accept', 'refuse'], {}, [state.scores[reply], state.scores[player]]);
          refusal = verdict.action === 'refuse' || R.proveOfferLoss({ trump: state.trump }, { valid: true, stock: state.stock.length, hand: state.hands[reply].map(code => ({ code })),
            table: [], taken: [state.taken[reply], state.taken[player]], opponentCount: state.hands[player].length }, {});
        }
        state = S.step(state, { type: refusal ? 'refuse' : 'accept', player: reply });
        opp.raises[who]++; if (refusal) opp.refused[1 - who]++; if (raiseBy === 'site') opp.site[1]++;
        ms[who].push(Math.round((Date.now() - t) / CLOCK_F));
        continue;
      }
      const empty = state.stock.length === 0;
      const view = { ...observation, site: empty ? 'harbor' : 'arena', player: 0, leader: Number(state.leader !== player), scores: [state.scores[player], state.scores[1 - player]],
        playedByPlayer: [state.taken[player], state.taken[1 - player]], table: state.table ? { ...state.table, player: 1 } : null };
      // With cards in the stock the core sees arena moves: every set once as 'play' (give lists every set, beat only beating ones).
      let moves = empty ? legal.filter(a => a.cards).map(a => ({ ...a, player: 0 }))
        : legal.filter(a => a.cards && a.type !== 'beat').map(a => ({ ...a, type: a.type === 'give' ? 'play' : a.type, player: 0 }));
      const styled = C === inc && OPP_STYLE !== 'net' && !empty;
      if (C === inc && !empty) opp.decisions++;
      let forced = null;
      if (styled && OPP_STYLE === 'let') {
        const lead = state.table?.cards;
        if (lead?.length === 1 && !lead[0].endsWith(state.trump) && CHEAP.has(lead[0].slice(0, -1)) && giveRng() < LET_P) {
          const kept = moves.filter(m => cover(lead, m.cards, state.trump) === null);
          if (kept.length && kept.length < moves.length) { moves = kept; opp.let++; }
        }
      } else if (styled) {
        const suit = OPP_STYLE === 'lead4' ? keeping(state, player) : collecting(state, player), kept = suit ? moves.filter(m => !m.cards.some(c => c.endsWith(suit))) : moves;
        const four = OPP_STYLE === 'lead4' && suit && !state.table ? state.hands[player].filter(c => c.endsWith(suit)) : [];
        if (four.length >= 4) forced = moves.find(m => m.type === 'lead' && m.cards.length === four.length && four.every(c => m.cards.includes(c))) ?? null;
        if (forced) opp.forced4++;
        else if (kept.length && kept.length < moves.length) { moves = kept; opp.collect++; }
      }
      const trace = {};
      let move = forced ?? (empty ? C.base : C.chooseAction)(C.model, view, moves, trace, { rolloutReviews: true });
      if (move.type === 'lead' && move.cards.length >= 4) opp.lead4[who]++;
      if (!empty && move.type === 'play') move = { ...move, type: cover(state.table.cards, move.cards, state.trump) !== null ? 'beat' : 'give' };
      if (C === inc && !empty && move.type === 'beat') {
        opp.beating++;
        if (styled && OPP_STYLE !== 'let' && state.table.cards.length === 1 && S.sum([...state.table.cards, ...move.cards]) <= GIVE_MAX_POINTS && giveRng() < GIVE_P) { move = { ...move, type: 'give' }; opp.gives++; }
      }
      // RAISES=site: the candidate's x2 by chance on the chosen move, before playing it (as the advisor); he accepts with probability 0.5.
      if (site && who === 0 && coreRaise?.reason === 'outcome-unproven' && state.value.agreed === 1 && !state.value.pending && state.stock.length >= 2 &&
          C.chanceRaise(trace.winChance, matchScore)?.action === 'raise') {
        const refusal = raiseRng() >= 0.5;
        state = S.step(S.step({ ...state, events: [] }, { type: 'raise', player }), { type: refusal ? 'refuse' : 'accept', player: 1 - player });
        opp.raises[0]++; opp.site[0]++;
        // 19.12.2026: site time as for any move (the play-out check counts 1 / W); 438baa7-f35abde recorded the raw virtual time here.
        if (refusal) { opp.refused[1]++; const checkMs = (trace.leadPlayouts || trace.answerPlayouts)?.elapsedMs;
          ms[who].push(Math.round((Date.now() - t) / CLOCK_F - (Number.isFinite(checkMs) ? checkMs * (1 - 1 / PARALLEL_W[who]) : 0))); pend = null; continue; }
      }
      if (who === 1 && pend && state.table) { opp.take[pend][0]++; opp.take[pend][1] += move.type === 'beat'; }
      pend = who === 0 && move.type === 'lead' && state.stock.length >= 2 ? leadKind(move.cards, state.trump) : null;
      if (who === 1 && move.type === 'lead' && move.cards.length >= 4 && state.stock.length >= 2) opp.lead4s++;
      if (trace.harbor) { const k = trace.harbor.which, c = checks[who][k] ||= { changed: 0, gives: 0 }; // per kind: count by status, then changes
        c[trace.harbor.status] = (c[trace.harbor.status] || 0) + 1; if (trace.harbor.changed) { c.changed++; if (move.type === 'give') c.gives++; } }
      // Site time: the virtual clock; the play-out check of a lead or plain answer runs on 4 workers on the site (either side),
      // so that part counts 1 / W.
      const checkMs = (trace.leadPlayouts || trace.answerPlayouts)?.elapsedMs;
      ms[who].push(Math.round((Date.now() - t) / CLOCK_F - (Number.isFinite(checkMs) ? checkMs * (1 - 1 / PARALLEL_W[who]) : 0)));
      methods[who][trace.method ?? 'none'] = (methods[who][trace.method ?? 'none'] || 0) + 1;
      state = S.step({ ...state, events: [] }, { ...move, player });
    }
    mark(state);
    for (const w of [0, 1]) { opp.quintet[w] += held[w].has('quintet'); opp.trio[w] += held[w].has('trio') || (state.result?.reason === 'trio' && state.result.winner === (w === 0 ? s.seat : 1 - s.seat)); }
    if (state.phase === 'unresolved') return { ...s, issue: state.issue, ms, methods, deals, checks, opp };
    const w = state.result.winner;
    if (w === null) deals.drawn++; else if (w === s.seat) deals.won++; else deals.lost++;
    match = M.completeRound(match, state);
    if (match.phase === 'finished') return { ...s, win: Number(match.winner === s.seat), score: match.scores[s.seat], opponentScore: match.scores[1 - s.seat], ms, methods, deals, checks, opp };
    match = M.nextRound(match);
  }
  return { ...s, issue: 'round-limit', ms, methods, deals, checks, opp };
}
const FROZEN = {"simulator.cjs":"6176ad763b70d4efa97d2d4fa8ff58b9a905072336530c82907e393d4ac79383","round-value.cjs":"655fffd5d7e35f8bf9ecf40932af0687756c7af014380d95a4ddc3af241719c5"};
function checkFrozen(root) {
  for (const [f, h] of Object.entries(FROZEN)) {
    const got = require('node:crypto').createHash('sha256').update(fs.readFileSync(path.join(root, 'outputs/trio-agent', f))).digest('hex');
    if (got !== h) throw Error(`${f} in ${root} is not the frozen simulator file`);
  }
}
const round4 = x => Math.round(x * 1e4) / 1e4;
if (!isMainThread) {
  const { candRoot, incRoot, candModel, incModel, candThinkMs, incThinkMs, parallelScale } = workerData;
  PARALLEL_W = parallelScale;
  const cand = { ...load(candRoot, CAND_GIVE), model: JSON.parse(fs.readFileSync(candModel, 'utf8')) }, inc = { ...load(incRoot, false), model: JSON.parse(fs.readFileSync(incModel, 'utf8')) };
  const CB = require(path.join(candRoot, 'work/arena-browser.cjs')), IB = require(path.join(incRoot, 'work/arena-browser.cjs'));
  if (CB === IB) throw Error('the two sides load the same module');
  CB.setThinkBudget(candThinkMs); CB.setParallelScale(parallelScale[0]);
  if (CAND_EXTEND_MS > 0) { if (typeof CB.setThinkExtension !== 'function') throw Error('the candidate core has no setThinkExtension'); CB.setThinkExtension(CAND_EXTEND_MS); }
  IB.setThinkBudget(incThinkMs); IB.setParallelScale(parallelScale[1]);
  installClock();
  // (A) warm-up: JIT and a processor at its sustained speed before the first measured R.
  const w0 = realNow(); let warm;
  do warm = calibrate(incRoot, inc.model, CAL_WORLDS); while (realNow() - w0 < WARMUP_SEC * 1000);
  setRate(warm.R);
  parentPort.on('message', s => {
    if (!s) process.exit(0);
    const t0 = realNow(), cals = [];
    const result = playScenario(cand, inc, incRoot, s, () => { const c = calibrate(incRoot, inc.model, CAL_WORLDS); setRate(c.R); cals.push(c); });
    result.matchSec = Math.round((realNow() - t0) / 1000);
    const Rs = cals.map(c => c.R);
    result.calibration = { R: round4(Rs.reduce((a, b) => a + b, 0) / Rs.length), min: round4(Math.min(...Rs)), max: round4(Math.max(...Rs)),
      wps: Math.round(cals.reduce((a, c) => a + c.wps, 0) / cals.length * 10) / 10, perDeal: Rs.map(round4), worlds: CAL_WORLDS, warmup: { sec: WARMUP_SEC, R: round4(warm.R) } };
    parentPort.postMessage({ result });
  });
  parentPort.postMessage({ ready: true });
} else if (require.main === module) {
  const [candRoot, incRoot, candModel, incModel, outDir] = process.argv.slice(2, 7).map(p => path.resolve(p));
  const [start, groupsTotal, blockGroups, workers] = process.argv.slice(7, 11).map(Number);
  const candThinkMs = Number(process.argv[11]), incThinkMs = Number(process.argv[12]), parallelScale = String(process.argv[13]).split(',').map(Number);
  const stopFile = process.argv[14] ? path.resolve(process.argv[14]) : null;
  if (!(candThinkMs >= 100) || !(incThinkMs >= 100)) throw Error('two think budgets (ms) are required');
  if (parallelScale.length !== 2 || !parallelScale.every(x => x >= 1)) throw Error('cand-scale,inc-scale (>= 1) are required');
  if (!(blockGroups >= 1) || !(workers >= 1)) throw Error('block-groups and workers are required');
  checkFrozen(incRoot); checkFrozen(candRoot);
  if (!(start >= 1 && start + (groupsTotal - 1) * 64 + 63 <= 2000000000)) throw Error('seed range outside 1..2000000000');
  const E = require(path.join(incRoot, 'work/trio-evaluation-utils.cjs'));
  const all = E.scenarios({ start, groups: groupsTotal });
  const key = r => `${r.seed}:${r.firstLeader}:${r.seat}`, order = new Map(all.map((s, i) => [key(s), i]));
  fs.mkdirSync(outDir, { recursive: true });
  const pad = n => String(n).padStart(3, '0'), t0 = realNow();
  const blocks = [];
  for (let from = 0; from < groupsTotal; from += blockGroups) {
    const to = Math.min(groupsTotal, from + blockGroups);
    const B = { from, to, file: path.join(outDir, `versus-block-${pad(from)}-${pad(to)}.json`), progress: path.join(outDir, `progress-${from}-${to}.jsonl`),
      scenarios: all.filter(s => { const g = (s.seed - start) / 64; return g >= from && g < to; }), results: new Map(), closed: false };
    if (fs.existsSync(B.file)) B.closed = true;
    else if (fs.existsSync(B.progress))
      for (const line of fs.readFileSync(B.progress, 'utf8').split('\n').filter(Boolean)) { const r = JSON.parse(line); B.results.set(key(r), r); }
    blocks.push(B);
  }
  const blockOf = s => blocks[Math.floor((s.seed - start) / 64 / blockGroups)];
  function closeIfComplete(B) {
    if (B.closed || B.results.size < B.scenarios.length) return;
    const results = [...B.results.values()].sort((x, y) => order.get(key(x)) - order.get(key(y)));
    fs.writeFileSync(B.file, JSON.stringify({ oppStyle: OPP_STYLE, candGive: CAND_GIVE, candExtendMs: CAND_EXTEND_MS, collectMin: COLLECT_MIN, start, groupsTotal, from: B.from, to: B.to, workers, candThinkMs, incThinkMs, parallelScale,
      clock: 'thread-cpu-virtual-per-deal', queue: 'shared', wallSec: Math.round((realNow() - t0) / 1000), finishedAt: new Date().toISOString(), results }) + '\n');
    B.closed = true;
    console.log(JSON.stringify({ block: path.basename(B.file), matches: results.length }));
  }
  blocks.forEach(closeIfComplete);
  const todo = blocks.filter(B => !B.closed).flatMap(B => B.scenarios.filter(s => !B.results.has(key(s))));
  const total = all.length;
  let done = blocks.reduce((n, B) => n + (B.closed ? B.scenarios.length : B.results.size), 0), next = 0;
  const give = w => {
    if (next >= todo.length || (stopFile && fs.existsSync(stopFile))) w.postMessage(null);
    else w.postMessage(todo[next++]);
  };
  console.log(JSON.stringify({ start: true, done, total, todo: todo.length, workers }));
  Promise.all(Array.from({ length: Math.min(workers, todo.length) }, () => new Promise((resolve, reject) => {
    const w = new Worker(__filename, { workerData: { candRoot, incRoot, candModel, incModel, candThinkMs, incThinkMs, parallelScale } });
    w.on('message', m => {
      if (m.result) {
        const B = blockOf(m.result);
        if (!B.closed && !B.results.has(key(m.result))) {
          B.results.set(key(m.result), m.result); fs.appendFileSync(B.progress, JSON.stringify(m.result) + '\n'); done++;
          console.log(JSON.stringify({ done, total, sec: Math.round((realNow() - t0) / 1000) }));
          closeIfComplete(B);
        }
      }
      if (m.ready || m.result) give(w);
    });
    w.once('error', reject);
    w.once('exit', code => code === 0 ? resolve() : reject(Error('worker exit ' + code)));
  }))).then(() => {
    console.log(JSON.stringify({ finished: true, done, total, stopped: !!(stopFile && fs.existsSync(stopFile)), wallSec: Math.round((realNow() - t0) / 1000) }));
  }).catch(e => { console.error(e); process.exit(1); });
}

module.exports = { collecting, keeping, siteValue, siteAnswer, acceptLimit };
