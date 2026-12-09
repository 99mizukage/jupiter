# Jupiter

Engine, search and a learned move policy for a two-player trick-taking card game (36 cards, five-card hands, trumps).
The repository holds the compute core and runs its experiments on GitHub Actions.

## Layout

- `core/` — rules, simulator, endgame solver, play-out search and the value network (`core/outputs/arena-qnet/qnet.folded.json`).
- `check/` — control calculation: play-outs on 171 fixed positions with a fixed number of worlds, hashed.
  `check/fingerprint.txt` is the reference hash; a machine that gets another hash calculates differently.
- `data/matches.sealed` — recorded games, compressed and encrypted (AES-256-GCM). `tools/open-data.cjs` opens it
  with the key in the `DATA_KEY` environment variable (a repository secret).
- `.github/workflows/` — jobs.

## Run

Node.js 24.

```
node check/fingerprint.cjs
DATA_KEY=... node tools/open-data.cjs
```
