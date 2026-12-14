# Training a Yule Jostle network

A small AlphaZero-style network that learns the game by playing itself, with
Gumbel search. The plan and the reasons behind it are in
[docs/neural-network-plan.md](../docs/neural-network-plan.md).

## Pieces

| File | What it does |
| --- | --- |
| `yule/game.py` | The rules, a copy of `src/core.ts`. `tests/test_traces.py` replays games recorded by the TypeScript core and requires identical results. |
| `yule/symmetry.py` | The tree's 8 rotations and reflections, for positions, input planes and policies. |
| `yule/encode.py` | A position as 25 input planes, from the mover's side. |
| `yule/net.py` | Residual network (64 channels × 6 blocks, about 0.5 M parameters) with policy, value, win-type and turns-left heads. |
| `yule/mcts.py` | Gumbel search, many games in lockstep so the network sees one batch per simulation. |
| `yule/selfplay.py` | Self-play games and their training samples. |
| `yule/learn.py` | Replay buffer (with symmetry augmentation) and the training step. |
| `yule/pretrain.py` | Samples from alpha-beta games, for a head start. |
| `yule/arena.py` | Matches between networks, random play and the TypeScript players. |
| `yule/evaluate.py` | Plays a saved network against fixed opponents: `python -m yule.evaluate runs/x/best.pt --vs random greedy minimax:2`. |
| `yule/train.py` | The whole run: pre-training, self-play rounds, checkpoints, evaluation. |
| `runpod.sh` | Sets up a Runpod pod and starts a run in tmux. |

Two Node scripts feed it:
- `scripts/teacher-games.ts` plays alpha-beta games for pre-training.
- `scripts/bot-server.ts` lets Python play against `random`, `greedy`, `minimax:N` and `timed:MS`.

## Running it

```sh
pip install numpy torch pytest
node scripts/export-traces.ts --games 1000          # from the repo root: games for the rules check
(cd train && python -m pytest -q)

node scripts/teacher-games.ts --games 2000 --depth 2 --out train/teacher.jsonl.gz
cd train
python -m yule.train --out runs/local --hours 0.5 --teacher teacher.jsonl.gz
```

The run writes `runs/<name>/log.jsonl`. It has one line per round with losses,
game lengths, win types and the first player's score. Every `--eval-every`
rounds there is an `eval` line with results against the best network so far and
against the yardstick (`minimax:2` by default). Starting the same command again
resumes from `runs/<name>/latest.pt`.

On a Runpod pod: `bash train/runpod.sh pilot` (see the script's header).

On the Arnes cluster (SLING): `bash train/hpc/arnes.sh` on the login node. Every step, from getting an account to collecting the results, is in [hpc/ARNES.md](hpc/ARNES.md).
