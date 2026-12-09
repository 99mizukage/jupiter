'use strict';
// Does this machine calculate exactly what the reference computer calculates? Play-outs on 171 fixed positions with a fixed number of worlds
// (no time limits, so the result is the same everywhere), hashed. node check/fingerprint.cjs [core-dir] prints the hash;
// with check/fingerprint.txt beside it, a different hash is an error.
const fs = require('fs'), path = require('path'), crypto = require('crypto');
const D = path.resolve(process.argv[2] || path.join(__dirname, '..', 'core'));
const B = require(path.join(D, 'work/arena-browser.cjs')), P = require(path.join(D, 'work/arena-playout.cjs'));
const policy = B.playoutPolicy(JSON.parse(fs.readFileSync(path.join(D, 'outputs/arena-qnet/qnet.folded.json'), 'utf8')));
const pos = JSON.parse(fs.readFileSync(process.argv[3] || path.join(__dirname, 'positions.json'), 'utf8'));
const h = crypto.createHash('sha256');
for (const p of pos) {
  const e = P.evaluateCandidates({...p.observation, value: {agreed: 1, lastProposer: null, pending: null}}, p.legal, policy, {maxMs: Infinity, minWorlds: 1, maxWorlds: 8});
  h.update(JSON.stringify([e.status, e.worlds, e.means, e.pointMeans]));
}
const got = h.digest('hex'), f = path.join(__dirname, 'fingerprint.txt');
console.log(got, pos.length, 'positions', process.platform, process.arch, process.version);
if (fs.existsSync(f) && fs.readFileSync(f, 'utf8').trim() !== got) { console.error('DIFFERENT from the reference computer'); process.exit(1); }
