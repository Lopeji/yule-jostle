# Learning Yule Jostle's strategy with a self-taught network

**Goal:** find out how this game is really won, and turn that into rules of
thumb a person can use. Strength comes second. A network that teaches itself
by self-play has to discover the strategy: which first moves matter, what a
captured bell is worth against a snowman, when to hunt bells and when to build.
We then read the strategy back out of it. The network that comes out of this
also makes a much stronger computer opponent, and powers a "coach" overlay in
the browser game.

**Approach in one line:** a small AlphaZero-style network (policy + value)
trained by Gumbel self-play on one Runpod GPU pod. We start it off from games
played by our alpha-beta search, judge it against that search, and check every
strategy claim against measured results.

**Budget:** under $50 of Runpod time for the full run, after a $1–2 pilot that
replaces the estimates below with measurements. See [Compute and cost](#compute-and-cost).

---

## Where we start

The search engine is already in good shape. That matters, because it is both
the yardstick and the source of the first training data.

- **Verified fast rules** (`src/core.ts`). These are the rules on typed arrays,
  with moves as integers. A test plays hundreds of random games through it and
  through the reference engine side by side, and checks every legal-move list,
  position and evaluation. The search visits about 70,000 positions a second
  in Node.
- **Search** (`src/search.ts`): alpha-beta, iterative deepening, transposition
  table, killer moves and ordering by a quick evaluation. It is 10–20× faster
  than the first version, with identical results. Four turns ahead takes
  0.1–3 s; in the old version that took 1–13 s.
- **Arena** (`scripts/arena.ts`). Every strength claim is a match. Each opening
  is played twice, once with each player on each side.
- **Tuned evaluation** (`scripts/tune.ts`). The evaluation's 12 weights are
  fitted to the results of 2,000 self-play games.

### What the games already say

**Reading one more turn ahead wins almost every time.** In these matches,
every opening was random and was played twice, once from each side:

| Match | Wins | Draws | Losses | Elo |
| --- | --- | --- | --- | --- |
| 2 turns vs 1 turn | 98 | 2 | 0 | +798 ± 156 |
| 3 turns vs 2 turns | 53 | 5 | 2 | +436 ± 258 |
| 4 turns vs 3 turns | 30 | 2 | 8 | +215 ± 143 |

So the game rewards reading ahead, with no ceiling in sight yet. Good
strategy can't be found by looking a move or two deep; it has to be
discovered.

**2,000 games between two-turn searchers, after three random opening turns
each:**

- **Going first helps.** The first player won 1,109 of 1,882 decided games
  (58.9%, ± 2.2%).
- **Most games end in a parade:** 1,208 of 2,000 (60%). Bells took 415
  (21%), the family win 259 (13%), and 118 were drawn at the 200-turn limit.
- **Games are long:** 65.4 turns on average.

**What tuning learned about value.** Fitting the evaluation to those results
(`npm run tune`) changed the hand-picked weights a lot:

| Feature | Hand-picked | Fitted |
| --- | --- | --- |
| Snowman on the tree | 40 | **94** |
| Snowman still in supply | 40 | **82** |
| Captured bell | 150 | **90** |
| Two snowmen and a gap in a row | 45 | 13 |
| Row of three snowballs, ready to build | 40 | 10 |

- **Snowmen are the real material.** One is worth about as much as a captured
  bell, wherever it is.
- **Threats are worth little in the evaluation**, because the search sees
  them coming anyway.

The fitted weights beat the hand-picked ones:
- A first fit from 300 games won 161, drew 8 and lost 31 at two turns
  (+269 ± 65 Elo).
- The final fit, from 2,000 games, scored 107–8–85 against that first fit,
  and 63–2–35 against the hand-picked weights at three turns (+100 ± 72 Elo).

The engine now plays with the final fit.

All of this comes from fairly weak players. Whether it holds at strong play is
the first thing the network should answer, because weak players may simply
never punish an early mistake.

---

## The pieces

### 1. Rules in Python, checked against the TypeScript

Training code lives in Python (PyTorch). The rules get a small Python port in
`train/yule/`, written to mirror `src/core.ts` function for function, with the
same integer move codes.

There must be exactly one game, so the port is never trusted on its own:

- `scripts/export-traces.ts` writes a few thousand random games from the
  TypeScript core. Each game records every position, its legal move codes and
  the move played.
- A Python test replays every trace and requires the same legal moves and the
  same resulting position at every step.
- CI runs both, so a rules change in one language that isn't made in the other
  fails the build.

### 2. What the network sees and chooses

| | |
| --- | --- |
| **Input** | 7×7 planes from the mover's point of view, about 23 in all. Six are for my and the opponent's snowballs, snowmen and bell. Then come the tree mask, four planes for the levels, and three for the phase (hang / place / choose). One marks the squares offered in a choose phase. The last eight are constant planes for supplies, bells in hand and bells captured, each scaled to 0–1. |
| **Moves** | The 280 move codes of `src/core.ts`: 49 snowball placements, 49 snowman placements, 49 hangs, 49 gathers and 84 rows to build. Illegal codes are masked out. |
| **Symmetry** | The tree, the pushes and the rows are all unchanged by the square's 8 rotations and reflections. Each position therefore becomes 8 training examples, and the search can average over them. A test checks the symmetry tables against the rules. |

A turn can be several decisions: hang, then place, then perhaps choose. Each
decision is its own move for the network and the search. The value's sign
flips only when the player changes.

### 3. The network

A small residual network, because the board is tiny. Its size is set by what
the browser can run, not by the GPU.

- 6 residual blocks of 64 channels: about 0.5 M parameters, about 45 M
  multiply-adds per position.
- **Policy head:** 280 logits.
- **Value head:** the expected result for the mover, from −1 to +1.
- **Two extra heads that exist for learning strategy:**
  - *how the game will end*: parade, family, bells or draw, as a 4-way
    probability;
  - *how many turns remain*.

  They make training a little easier. More importantly, they let us ask the
  network what plan is on in any position.

### 4. Search and self-play

- **Gumbel AlphaZero** (Danihelka et al., 2022). It still improves the policy
  with very few simulations: 32 per decision in training, 128–400 when judging
  or analysing. That is the main cost saver; classic AlphaZero needs about
  800.
- **Variety:**
  - Gumbel noise at the root.
  - Sampling from the improved policy for the first 6 turns, then playing the
    best move.
  - 10% of games start from positions with a random first turn, so openings
    the network dislikes still get explored.
- **Training targets:** the improved policy from the search; the game result,
  averaged with the search's own value to reduce noise; the actual win type;
  and the number of turns left.
- **The loop:** self-play workers write games to a replay buffer holding the
  last ~250k positions. The trainer samples batches of 1,024 with symmetry
  augmentation. A new network is published to the workers every 1,000 steps.

### 5. A head start from the alpha-beta engine

Starting from random play wastes the first hours on learning that three
snowmen in a row wins. Instead:

1. Generate about 50k games with the tuned alpha-beta at depth 3, using random
   openings, in Node on the CPUs (`scripts/tune.ts` already does this at
   depth 2).
2. Record the searched best move as a one-hot policy, plus the result, win
   type and turns left.
3. Pre-train the network on them for an hour, then switch to self-play.

The pre-trained network inherits the search's habits. Self-play is what gets
rid of them, so we don't stop early.

### 6. Measuring progress

- **A fixed yardstick:** every 2 hours, 200 games against `timed:1000`
  (alpha-beta, 1 s a move) at 128 simulations. Elo is reported against that
  fixed opponent, so the numbers from different checkpoints can be compared.
- **Against itself:** each new checkpoint plays the previous best, 200 games.
  This catches a network that gets worse while the loss still looks fine.
- **Stop:** when three yardstick checks in a row gain less than 20 Elo.

---

## Learning the strategy

This is the part the run is for. Each item is a script in `train/analysis/`
that produces a short report with numbers, saved next to the checkpoint it
used.

1. **Is going first an advantage?** About 2,000 games of the final network
   against itself at 400 simulations: the first player's score with a 95%
   interval. Then again with the second player getting one extra bell, to see
   whether that balances it.
2. **Opening book.** The search's visit counts for:
   - the first bell;
   - Frost's first placement;
   - Holly's reply to each of Frost's three most common first placements.

   Each is shown as a heat map on the tree, with the network's win percentage
   for every square.
3. **What things are worth.** The value output, regressed on the 12
   evaluation features plus new ones:
   - control of the top square;
   - bells one push from falling;
   - snowmen in the supply versus on the tree.

   The coefficients are the network's own price list, for example "a captured
   bell is worth 1.8 snowmen". Each is compared with the tuned alpha-beta
   weights.
4. **Plans.** The win-type head across a game shows when the expected way of
   winning flips, say from parade to bells, and what moves caused it. Clusters
   of such moments become named plans.
5. **Disagreements.** Positions where the network and the alpha-beta search
   disagree most. They become puzzles ("find the move"), and they are where
   the hand-written rules are wrong.
6. **Rules of thumb, tested.** A short written guide of 5–10 principles. Each
   one is tested: added to the alpha-beta evaluation as a feature, the
   principle has to win games in the arena. A principle that doesn't win
   games is dropped.
7. **In the browser.** A "coach" switch shows the network's move heat map and
   its win percentage in place of the eval bar's score. It also gets a
   "master" level.
   - The 0.5 M-parameter network runs in the Web Worker. The page's frame
     can't fetch code from other sites, so it can't load a library from a CDN.
     Inference is therefore plain TypeScript, or onnxruntime-web with its
     `.wasm` file shipped as one of the page's own files.
   - Target: about 10 ms per position, so 100–200 simulations in 1–2 seconds.
     If the full network is too slow, a smaller 4×48 network is distilled from
     it.

---

## Running it on Runpod

### Choice of machine

Self-play is CPU work (rules plus tree search), and the network is tiny. So
the pod needs many vCPUs and almost any GPU. From the Runpod GPU catalog
(`list-gpu-types`, pods, secure cloud, at least 8 vCPUs per GPU, read on
2026-12-13):

| GPU | VRAM | $/h (secure) | $/h (community) | Stock | Min vCPUs (from the read) | Where |
| --- | --- | --- | --- | --- | --- | --- |
| **RTX 3090** | 24 GB | **0.50** | 0.22 | Low | 32 | EU-CZ-1 |
| RTX A5000 | 24 GB | 0.27 | 0.16 | Low | 9 | CA-MTL-1 |
| RTX 4000 Ada | 20 GB | 0.28 | 0.20 | Low | 9 | EU-RO-1, EUR-IS-1 |
| RTX PRO 4000 | 24 GB | 0.57 | — | High | 9 | EU-RO-1 |
| A40 | 48 GB | 0.59 | 0.35 | High | 9 | CA-MTL-1 (low), EU-SE-1 (medium) |
| RTX 4090 | 24 GB | 0.89 | 0.34 | Low | 12 | EU-RO-1, EUR-IS-2, US-IL-1 |
| RTX 5090 | 32 GB | 1.39 | 0.69 | Low | 32 | EU-CZ-1 |

CPU-only pods, for generating the head-start games in Node: from the CPU
catalog (`list-cpu-types`, pods, read on 2026-12-13), compute-optimised
**cpu3c at $0.03 per vCPU-hour**. It goes up to 32 vCPUs and has high stock in
EU-RO-1, EUR-IS-1 and US-CA-2. cpu5c is $0.035 per vCPU-hour, high stock in
EU-RO-1.

**Pick:**
- **The RTX 3090 pod** in the secure cloud: the only cheap card whose pods the
  read shows starting at 32 vCPUs.
- **If it's out of stock:** an A40 or RTX PRO 4000 (high stock, 9 vCPUs) for
  training, plus a 32-vCPU cpu3c pod running self-play workers. The two share
  a network volume for games and checkpoints.

Stock is "low" for most cards, so check it again with the same read on the
day.

**Re-read on 2026-12-14**, requiring at least 24 vCPUs per GPU and a CUDA
12.8 host or newer:

| GPU | $/h (secure) | Stock | Min vCPUs | Where |
| --- | --- | --- | --- | --- |
| RTX 3090 (24 GB) | 0.50 | Low | 32 | EU-CZ-1 |
| RTX PRO 4000 (24 GB) | 0.57 | Low | 32 | EU-RO-1 |
| RTX PRO 4500 (32 GB) | 0.72 | High | 25 | EU-CZ-1 (low), EU-RO-1 (medium) |
| RTX 5090 (32 GB) | 1.39 | Low | 48 | EUR-IS-1 |

With that many vCPUs, the A40 and RTX 4090 showed no stock.

The data-centre read (`list-data-centers`) shows that EU-CZ-1 offers no
network volumes. A 3090 pod there keeps its data on its own volume disk
instead: $0.10 per GB-month while running and $0.20 while stopped. That disk
survives stopping the pod, which is all the pilot needs. EU-RO-1 has network
volumes at $0.09 per GB-month, should the main run need a pod it can replace.

### Setup

The pod runs Runpod's PyTorch image. Nothing needs building:

1. **Code:** the repository goes to `/workspace/yule-jostle`, by `git clone`
   with a read-only token or by `runpodctl send`.
2. **Install and check:** `train/runpod/setup.sh` installs Node 24. It then
   re-checks the Python rules against fresh TypeScript traces on the pod.
3. **Pilot:** `train/runpod/pilot.sh`, run in `tmux`, does three things:
   - plays the head-start games on every core;
   - pre-trains, then trains for 1.5 hours;
   - stops the pod.
4. **Where data goes:** everything is written under `/workspace/data`.
5. **Logs:** `log.jsonl` has a line per iteration (losses, games per second)
   and per evaluation (score and Elo against the yardstick).
6. **Resuming:** a stopped pod resumes from its last checkpoint when the run
   is started again.
7. **At the end:** copy the final network into the repo for the browser, and
   its reports into `docs/strategy/`.

### Compute and cost

**These are estimates, to be replaced by the pilot's measurements.** Prices
are from the catalog reads above.

| Step | Work | Time (estimate) | Cost at the read price |
| --- | --- | --- | --- |
| **Pilot** | RTX 3090 pod at $0.50 an hour, in five steps: about 10 min of setup and a quick check; about 15 min of 6,000 head-start games; pre-training; 1.5 h of self-play; then evaluations. It measures games per hour, GPU and CPU use, and whether the network beats depth-2 search. A hard cap stops the pod after 3 h. | 2–2.5 h (3 h at most) | ≈ $1.00–1.25 (at most $1.50), plus pennies for the disk |
| **Head-start games** | 50k games at depth 3, about 3–4 s of CPU each (measured on a laptop), on a 32-vCPU cpu3c pod at 32 × $0.03 an hour | ≈ 2 h | ≈ $2 |
| **Main run** | About 500k–1M self-play games of about 65 turns, each turn 1–3 decisions of 32 simulations. Guessed at 15–30 games/s on 32 vCPUs, plus training | 10–30 h | ≈ $5–15 |
| **Analysis** | 2,000+ strong games at 400 simulations, and the reports | 3–6 h | ≈ $2–3 |
| **Margin** | Restarts, a second run with fixes | | ≈ $15 |
| **Total** | | | **under $50** |

The biggest unknown is how fast the Python self-play is. On the laptop, the
search's own Python code manages about 1,300 simulations a second per core,
without the network. 28 workers on the pod would then give roughly
35,000–70,000 simulations a second: 20–40 games a second, if the GPU keeps
up. If the pilot shows
fewer than 10 games/s:
- first, run the rules and tree search in Numba or as batched NumPy;
- the bigger step is a JAX port in which thousands of games run at once on the
  GPU, the way the Pgx/mctx libraries do it. The board's fixed shape and
  fixed 280-move space suit that well. It's more work, so it's only worth it
  if the pilot says so.

---

## Pilot results (2026-12-14)

The RTX 3090 had sold out, so the pilot ran on an RTX PRO 4500 pod in
EU-CZ-1 at $0.72 an hour, with no volume disk. The pod had 32 vCPUs but a
CPU quota of about 27, and `nproc` showed the host's 256 cores. It used 24
self-play workers and 27 processes for the head-start games.

| Step | Time |
| --- | --- |
| Setup and the rules check (10 of 10 passed) | under 1 minute |
| Quick check round | about 1 minute |
| 6,021 head-start games at depth 3 | 8 minutes |
| Pre-training (3,000 steps on 272,249 positions) | 1 minute |
| Self-play and training: 115 rounds, 44,160 games, 2.58 million positions | 1.5 hours |
| Final tests and pushing the results | 4 minutes |

**Speed:** about 11 self-play games a second on average (5–13 per round).
The GPU was only about 5% busy: the Python search on the CPU is the limit,
as expected. Training took 6% of the time.

**Strength**, all at 128 simulations a move with 2 random opening turns:

| After | Opponent | Won | Drawn | Lost | Elo |
| --- | --- | --- | --- | --- | --- |
| Pre-training only | depth-2 search | 36 | 0 | 4 | +382 ± 255 |
| Rounds 5–115 (23 checks) | depth-2 search | 37–40 | 0–2 | 0–3 | saturated |
| The final network | depth-4 search | 34 | 1 | 5 | +319 ± 202 |
| The final network | `timed:1000` | 36 | 0 | 4 | +382 ± 255 |

The main run's target (beat `timed:1000` by a clear margin) is already met.
The next yardstick needs to be stronger: longer time per move, or the
network against an earlier version of itself.

**What self-play shows so far:**
- Games end in a parade about 60% of the time and in bells about 37%; a
  full family is rare (3%).
- The first player scores 0.51–0.53, so the game is close to fair.
- Games got longer as the network improved, from 37 turns early on to about
  48–52.
- The policy's entropy halved (1.23 to 0.67): it became much surer of its
  moves.

**Cost:** about 1 hour 50 minutes of pod time, roughly $1.30.

## Milestones

| # | What | Where | Done when |
| --- | --- | --- | --- |
| 0 | Fast verified rules, search, arena, tuned evaluation | Laptop | ✅ Done (this change) |
| 1 | Python rules port with trace tests and symmetry tables | Laptop | ✅ 5,000 games (195,479 moves) replay identically; CI replays 1,000 on every push |
| 2 | Network, Gumbel search, self-play and trainer, smoke-tested | Laptop CPU | Built, and the whole loop runs. A 7-minute CPU run with a tiny network drew 10–10 with greedy after pre-training. It then won 15–5 in two 20-game checks after self-play. That is too few games to call it learning, and the planned 30-minute test hasn't been run. |
| 3 | Head-start games and pre-training | Pod | ✅ 6,021 depth-3 games in 8 minutes on 27 cores; one minute of pre-training, then 36–4 against depth-2 search |
| 4 | Pilot on Runpod | RTX PRO 4500 pod | ✅ See "Pilot results" below. The final network beat depth-4 search 34–5 (1 draw) and `timed:1000` 36–4 |
| 5 | Main run | RTX 3090 pod | The stop rule fires; the final network beats `timed:1000` by a clear margin |
| 6 | Strategy reports | Pod + laptop | The seven analyses above written up in `docs/strategy/` |
| 7 | In the browser: master level and coach overlay | Laptop | ✅ The pilot's network runs in the worker at about 21 ms a position on a laptop, so master gets up to 128 simulations in its 3 seconds. The coach shades the moves by the searched policy, shows the chances (the searched value with the outcome head's draw chance) in the eval bar, and names the likely ending. The page can also watch two computers play |

## Risks and what we do about them

- **The Python rules drift from the TypeScript ones.** Trace replays in CI;
  one set of move codes in both languages.
- **Self-play is too slow in Python.** The pilot measures it before the money
  is spent; Numba or JAX are the next steps.
- **The network learns a narrow style and gets exploited.** The fixed
  alpha-beta yardstick, Gumbel noise, sampled openings and 10% randomised
  starts.
- **Games that never end.** The engine's turn limit (300) counts as a draw in
  training. The turns-left head shows whether long games are real or a
  learning problem.
- **First player wins by force.** That would be a strategy finding, not a
  failure. The analysis would then look at a handicap, such as an extra bell
  for the second player, that evens it out.
