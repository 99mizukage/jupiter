# Jupiter

Engine, search and a learned move policy for a two-player trick-taking card game (36 cards, five-card hands, trumps).
The repository holds the compute core and runs its experiments on GitHub Actions.

## Layout

- `core/` — rules, simulator, endgame solver, play-out search and the value network (`core/outputs/arena-qnet/qnet.folded.json`).
- `check/` — control calculation: play-outs on 171 fixed positions with a fixed number of worlds, hashed.
  `check/fingerprint.txt` is the reference hash; a machine that gets another hash calculates differently.
- `data/matches.sealed` — recorded games, compressed and encrypted (AES-256-GCM). `tools/open-data.cjs` opens it
  with the key in the `DATA_KEY` environment variable (a repository secret).
- `study/hardset.cjs` — hard positions: every recorded move with 2+ legal moves and cards left in the stock, from deals
  that were lost or drawn; the reference answer is a play-out estimate of every legal move on 4096 common worlds.
  Workflow `hardset` computes it in shards; results leave a job only sealed (`tools/box.cjs`, same key).
- `study/hardset-play.cjs` — a version of the core plays the hard positions with the site's time budget (virtual clock: thread CPU
  time scaled to the speed of the site's worker); workflow `hardset-play`. `study/hardset-score.cjs` scores choices against the
  reference (loss of winning chance, clear errors, 95 % intervals by a bootstrap over matches) and compares two versions.
- `study/versus.cjs`, `study/match.cjs` — matches between two versions of the core: groups of 4 mirrored matches per seed,
  virtual clock as above; workflow `versus` spreads the groups over jobs, results leave a job sealed.
- `study/exploit.cjs`, `study/learner.py` — the exploiter: a network trained only against the controller's play-out policy
  (exact deal value at an empty stock), generation after generation; workflow `exploit` runs independent lines.
- `.github/workflows/` — jobs.

## Run

Node.js 24.

```
node check/fingerprint.cjs
DATA_KEY=... node tools/open-data.cjs
```
