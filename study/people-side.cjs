'use strict';
// The hidden page of version 0.2.74 as one side of study/versus.cjs (workflow versus, input exploiter = people). Placed as
// work/arena-browser.cjs of a copy of core-0274, with the original renamed to work/arena-browser-base.cjs. On the site the
// play-out checks of leads and plain answers run on the page's workers, where the opponent moves by the model of people
// (arena-people.cjs) and our side by the core's play-out policy; here the same check runs in this thread with the same policy
// and the same worlds (the workers draw them in the order of evaluateCandidates). Everything else is the core as it is.
const B = require('./arena-browser-base.cjs'), Pp = require('./arena-people.cjs'), N = require('./neural-policy.cjs');
const {playoutLeadReview} = require('./arena-lead-search.cjs');
const compiled = new WeakMap(); // the workers compile the network once
let current = null;
B.setLeadReviewOverride((observation, legal, fallback, trace, policy, limits) =>
  playoutLeadReview(observation, legal, fallback, trace, Pp.twoSided(policy, Pp.people(current, policy), observation.player), limits));
function chooseAction(model, observation, legal, trace, options) {
  if (model?.format === N.format && !compiled.has(model)) compiled.set(model, N.compile(model));
  current = compiled.get(model) ?? model;
  return B.chooseAction(model, observation, legal, trace, options);
}
module.exports = {...B, chooseAction};
