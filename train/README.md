# Training a self-taught network

This folder trains a network to play Yule Jostle by playing itself, in the
style of AlphaZero, so we can learn the game's strategy from it. The plan,
costs and goals are in [docs/neural-network-plan.md](../docs/neural-network-plan.md).

## The pieces

| File | What it does |
| --- | --- |
| `yule/game.py` | The rules in Python, mirroring `src/core.ts`. The board tables come from `yule/standard.json`, which is exported from TypeScript. |
| `yule/symmetry.py` | The tree's 8 rotations and reflections, as permutations of squares and of moves. |
| `yule/encode.py` | A position as 25 planes over the 7×7 grid, from the mover's side. |
| `yule/net.py` | A small residual network. It predicts a policy over all 280 move codes, the value, how the game will end, and the number of turns left. |
| `yule/mcts.py` | Gumbel AlphaZero search, run in lockstep across many games so the network evaluates leaves in batches. |
| `yule/selfplay.py` | Plays self-play games and keeps every searched position as a training sample. |
| `yule/learn.py` | The replay buffer, the network as an evaluator, and the training step, which uses symmetry augmentation. |
| `yule/teacher.py` | Turns head-start games from the alpha-beta engine into samples. |
| `yule/opponent.py` | Plays the network against the TypeScript engine's players through `scripts/move-server.ts`. |
| `yule/run.py` | The training loop: self-play, then train, checkpoint and evaluate, repeated. It resumes from its output folder. |
| `yule/export.py` | Writes a network for the TypeScript engine (`models/*.ynet`): batch norms folded in, float16 weights. It also writes `test/fixtures/net-golden.json`, outputs and search results that `test/net.test.ts` checks `src/net.ts` against. |

## Checking the rules

The Python rules are checked against the TypeScript ones: thousands of
recorded games must replay identically, move for move. CI runs this on every
push.

```sh
node scripts/export-traces.ts --games 5000     # writes train/traces.jsonl.gz
cd train && python -m pytest -q
```

Change the board tables (the layout, rows or levels) only in TypeScript, then
re-export them:

```sh
node scripts/export-traces.ts --tables         # writes train/yule/standard.json
```

## Running on a laptop

You need Python 3.10+ with `numpy`, `torch` (the CPU build is enough) and
`pytest`, and Node 22.18+.

On Windows, keep the virtual environment on a short path such as
`C:\venvs\yule`. PyTorch's DLLs fail to load from very long paths.

```sh
for s in 1 2 3 4; do node scripts/teacher-games.ts --depth 2 --games 150 --seed $s --out train/data/teacher-d2-$s.jsonl.gz & done; wait
cd train
python -m yule.run --config configs/smoke.json --out runs/smoke
python -m yule.opponent --net runs/smoke/latest.pt --opponent greedy --games 40
```

`configs/smoke.json` uses a tiny network and a few minutes of play. It shows
that everything runs, not how strong the network can get. A laptop CPU
manages only a few hundred network evaluations a second, while a GPU manages
hundreds of thousands.

## Running on Runpod

Use a pod with a GPU and many vCPUs: self-play is mostly CPU work.
Everything is kept under `/workspace`. That is either the pod's own volume
disk, which survives stopping the pod, or a network volume where the data
centre offers one. Get the repository to `/workspace/yule-jostle` (see
`runpod/setup.sh`), then run:

```sh
tmux new -s pilot
bash /workspace/yule-jostle/train/runpod/pilot.sh
```

The pilot script:
1. installs Node and checks the Python rules against fresh TypeScript traces;
2. runs one quick iteration, to check the GPU workers, training and the
   evaluation before spending real time;
3. plays 6,000 head-start games at depth 3 on every core;
4. pre-trains, then trains for 1.5 hours (`max_hours` in `configs/pilot.json`).

The pod stops itself when the script ends, whether it succeeded or failed,
and in any case after 3 hours of wall time (`MAX_HOURS`). After that only its
disk keeps billing. The script refuses to start if the pod couldn't stop
itself. Set `KEEP_POD=1` to run it anyway.

A pod with no volume disk loses its files when it stops. For one, set
`GRACE_MINUTES`: when the run ends, the script creates `$DATA/done` and waits
that long for the results to be copied off (create `$DATA/collected` to say
they have been) before stopping the pod. On a pod whose `nproc` shows the
host's cores rather than its own, set `CORES` and `WORKERS` too.

Everything goes to `/workspace/data`. The log in `runs/pilot/log.jsonl` has a
line per iteration and per evaluation, including games per second and the
score against `minimax:2`. Those numbers set the budget for the main run.

## Running on the Arnes cluster (SLING)

One command typed on the login node, `bash train/hpc/arnes.sh`, sets up on a
compute node with `srun` (the first time only) and submits a GPU job with
`sbatch` that runs the rules check, the head-start games and
the training (`configs/arnes.json`). Every step, from getting an account to
collecting the results, is in [hpc/ARNES.md](hpc/ARNES.md).
