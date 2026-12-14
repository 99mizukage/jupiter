'use strict';

const validScore = score => Array.isArray(score) && score.length === 2 &&
  score.every(points => Number.isInteger(points) && points >= 0);
const resultFromCards = ([ours, theirs]) => ours === theirs ? 'draw' : ours > theirs ? 'win' : 'loss';

class RoundResults {
  current = null;
  pending = null;

  finish(game, scores) {
    const hand = this.current;
    if (hand?.game !== game || hand.settled || !validScore(scores) || scores[0] + scores[1] !== 120) return [];
    hand.settled = resultFromCards(scores);
    return [{type: 'hand-result', game, round: hand.round, source: 'complete-card-score', scores, result: hand.settled}];
  }

  observe({game, round, matchScore, roundValue, explicit, scores, finalScores}, now) {
    const events = [];
    const emit = (hand, fields) => events.push({type: 'hand-result', game: hand.game, round: hand.round, ...fields});
    const score = validScore(matchScore) ? matchScore : null;
    if (!Number.isInteger(round) || round < 1) return events;
    const previous = this.current;
    if (!previous || previous.game !== game || previous.round !== round) {
      if (this.pending && !this.pending.hand.settled && !this.pending.reported) emit(this.pending.hand,
        {result: 'unknown', source: 'round-transition', reason: 'score-not-confirmed'});
      this.pending = previous?.game === game && previous.settled !== 'draw'
        ? {hand: previous, since: now} : null;
      this.current = {game, round, baseline: score?.slice() ?? null, value: null, settled: false};
    }
    const hand = this.current;
    if (Number.isInteger(roundValue) && roundValue >= 1 && roundValue <= 6) {
      hand.value = Math.max(hand.value ?? 0, roundValue);
    }
    if (explicit && !hand.settled) {
      emit(hand, {result: explicit, source: 'result-screen', scores});
      hand.settled = explicit;
    }
    events.push(...this.finish(game, finalScores));
    if (this.pending) {
      const pending = this.pending;
      const prior = pending.hand;
      const delta = score && prior.baseline && score.map((points, i) => points - prior.baseline[i]);
      const winner = delta && prior.value !== null && delta[0] === prior.value && delta[1] === 0 && prior.settled !== 'loss' ? 0
        : delta && prior.value !== null && delta[1] === prior.value && delta[0] === 0 && prior.settled !== 'win' ? 1 : null;
      if (winner === null || pending.winner !== winner) {
        pending.winner = winner;
        pending.stableSince = now;
      }
      if (winner !== null && now - pending.stableSince >= 450) {
        const settlement = {result: winner === 0 ? 'win' : 'loss', source: 'match-score',
          matchScoreBefore: prior.baseline, matchScoreAfter: score.slice(), matchPoints: prior.value};
        if (!prior.settled) emit(prior, settlement);
        else events.push({type: 'hand-settlement', game: prior.game, round: prior.round, ...settlement});
        hand.baseline = score.slice();
        this.pending = null;
      } else if (now - pending.since >= 1800 && !pending.reported) {
        if (!prior.settled) emit(prior, {result: 'unknown', source: 'round-transition', reason: 'score-not-confirmed'});
        // The score may still belong to the previous round.
        hand.baseline = null;
        pending.reported = true;
      }
    }
    return events;
  }
}

module.exports = {RoundResults, resultFromCards};
