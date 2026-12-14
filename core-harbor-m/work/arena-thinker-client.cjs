'use strict';
// T15 site trial: the page side of the hidden thinking page. The page computes a quick move at once (the network and the
// rules, no search) and asks the hidden page for the T15 decision; the move waits for the answer at most until THINK_TURN_MS
// from the start of the turn, then the quick move is played (safety move). An answer for a position that is no longer on
// the table is never used: it belongs to a recommendation object the page has already replaced.
const THINK_TURN_MS = 14000;

// 0.2.58.2: the hidden page finishes MARGIN_MS before the page's own deadline, so its answer arrives in time (in 0.2.58.1 piloth
// used 14.0 s, and 10 answers in 4 matches came a few milliseconds late).
const MARGIN_MS = 500;

function createThinkerClient({send, now, thinkMs = THINK_TURN_MS, minRemainingMs = 1500, marginMs = MARGIN_MS, onEvent = () => {}, maxFailures = 2}) {
  let state = send ? 'starting' : 'off', seq = 0, failures = 0, lastError = null, workers = null;
  const sameMove = (a, b) => a.type === b.type && a.cards.length === b.cards.length && a.cards.every(card => b.cards.includes(card));
  const client = {
    get state() { return state; },
    get workers() { return workers; },
    get lastError() { return lastError; },
    // Create the hidden page (background) and wait until it answers a ping; up to `tries` pings 500 ms apart.
    async start({tries = 12, wait = ms => new Promise(resolve => setTimeout(resolve, ms))} = {}) {
      if (!send) return state;
      state = 'starting';
      try {
        const created = await send({type: 'thinker-start'});
        if (created?.ok !== true) throw Error(created?.error || 'the hidden page was not created');
        for (let i = 0; i < tries; i++) {
          let pong = null;
          try { pong = await send({type: 'thinker-ping'}); } catch { pong = null; }
          if (pong?.ok === true) { state = 'ready'; workers = pong.workers; failures = 0; onEvent({type: 'thinker-state', state, workers}); return state; }
          if (pong?.ok === false) throw Error(pong.error || 'the hidden page failed');
          await wait(500);
        }
        throw Error('no answer from the hidden page');
      } catch (error) {
        state = 'off'; lastError = String(error?.message || error);
        onEvent({type: 'thinker-state', state, error: lastError});
        return state;
      }
    },
    // quick: the page's own recommendation without search ({view, action, decision, ids}); returns the recommendation to keep,
    // which is the quick move until the answer replaces it.
    ask(quick, turnStartedAt) {
      if (state !== 'ready' || !quick) return null;
      const id = ++seq, askedAt = now(), remainingMs = Math.max(minRemainingMs, thinkMs - marginMs - (askedAt - turnStartedAt));
      const rec = {...quick, decision: {...quick.decision}, thinking: {id, status: 'pending', askedAt, remainingMs, safety: quick.action.cards}};
      let request;
      try {
        request = send({type: 'think', id, signature: quick.view.signature, observation: quick.view.observation,
          legal: quick.view.legal.filter(move => move.type !== 'quintet'), remainingMs});
      } catch (error) { request = Promise.reject(error); }
      Promise.resolve(request).then(answer => settle(rec, answer), error => settle(rec, {ok: false, error: String(error?.message || error)}));
      return rec;
    },
    // 'wait' while the answer is pending inside the thinking time; 'fallback' when the hidden page failed early enough for the
    // page's own full decision; otherwise 'go' with the recommendation as it stands.
    gate(rec, t, turnStartedAt) {
      const thinking = rec?.thinking;
      if (!thinking) return 'go';
      if (thinking.status === 'pending') {
        if (t - turnStartedAt < thinkMs) return 'wait';
        thinking.status = 'deadline';
        rec.decision.thinker = {status: 'deadline', waitedMs: Math.round(t - thinking.askedAt), safety: thinking.safety};
        onEvent({type: 'think-deadline', id: thinking.id, waitedMs: Math.round(t - thinking.askedAt)});
        return 'go';
      }
      if (thinking.status === 'failed' && !thinking.fallbackUsed && t - turnStartedAt < thinkMs - 4000) { thinking.fallbackUsed = true; return 'fallback'; }
      return 'go';
    }
  };
  function settle(rec, answer) {
    const thinking = rec.thinking;
    if (thinking.status !== 'pending') { onEvent({type: 'think-late', id: thinking.id, status: thinking.status, ok: answer?.ok === true}); return; }
    const move = answer?.ok === true && answer.action ? rec.view.legal.find(m => sameMove(m, answer.action)) : null;
    if (!move) {
      thinking.status = 'failed';
      const error = answer?.ok === true ? 'answer-not-legal' : String(answer?.error || 'no answer');
      rec.decision.thinker = {status: 'failed', error, safety: thinking.safety};
      lastError = error;
      onEvent({type: 'think-failed', id: thinking.id, error});
      if (++failures >= maxFailures) { state = 'off'; onEvent({type: 'thinker-state', state, error: 'too many failures: ' + error}); }
      return;
    }
    failures = 0;
    thinking.status = 'done';
    rec.action = move;
    rec.ids = move.cards.map(code => rec.view.hand.find(card => card.code === code).id);
    rec.decision = {...answer.decision, thinker: {status: 'done', thinkMs: Math.round(answer.thinkMs), workers: answer.workers,
      parallelLead: answer.parallelLead, waitedMs: Math.round(now() - thinking.askedAt), safety: thinking.safety,
      changedFromSafety: !sameMove(move, {type: move.type, cards: thinking.safety})}};
  }
  return client;
}

module.exports = {createThinkerClient, THINK_TURN_MS, MARGIN_MS};
