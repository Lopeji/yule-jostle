# Yule Jostle

A festive push-and-promote board game for two players, and a small
TypeScript engine to play it with.

Frost and Holly take turns putting snowballs on a stepped snowy tree. Each
piece you place jostles every piece around it one square away. Line up three
of your pieces and they come back to you as snowmen, which are heavier and
harder to shove. You win with:

- **parade:** three of your snowmen in a row,
- **family:** all eight of your snowmen on the tree, or
- **jingle:** capturing all three of your opponent's bells. Each player keeps a
  bell hanging near the top of the tree, and knocking an opposing bell off
  captures it.

```
   a b c d e f g
7      . . .      7
6    . . . . .    6
5  . o h . . o .  5
4  . . x . . . .  4
3  . f . x . . .  3
2    . . . . .    2
1      . . .      1
   a b c d e f g
Frost (o O f)  supply: 6 snowballs, 0 snowmen  ·  bells in hand 2  ·  captured 0
Holly (x X h)  supply: 6 snowballs, 0 snowmen  ·  bells in hand 2  ·  captured 0
Turn 11: Frost to place a snowball or snowman
```

The tree has four levels, with level 1 the single top square. Bells hang on
level 2 and can never be pushed up a level. Snowballs and snowmen ignore the
levels.

```
   a b c d e f g
7      4 4 4      7
6    3 3 3 3 3    6
5  4 3 2 2 2 3 4  5
4  4 3 2 1 2 3 4  4
3  4 3 2 2 2 3 4  3
2    3 3 3 3 3    2
1      4 4 4      1
   a b c d e f g
```

The full rules are in [RULES.md](RULES.md), including how the engine settles
the cases the published rules leave open.

## Quick start

You need Node.js 22.18 or newer. Node runs the TypeScript directly, so there
is no build step.

```sh
npm install
npm run web                                    # play in the browser at http://localhost:5173
npm run play                                   # or in the terminal, as Frost against the computer
npm run play -- --frost greedy --holly minimax --seed 7   # watch the computer play itself
npm run selfplay -- --games 50 --frost minimax --holly greedy
npm run check                                  # typecheck + tests
```

### In the browser

`npm run web` serves the game at http://localhost:5173 and rebuilds it every
time you reload. Click a square to hang a bell or place a piece; choose
between snowball and snowman beside the board. Pick your side, who starts and
the computer's strength (easy, medium, hard or master), play two people on
one screen, or watch two computers play each other at levels you pick for each
(Pause holds the game, Undo steps back one move). Master is the trained network
(see below), and thinks for up to three seconds a move.

**Show coach** turns on the network's view of the position. Squares it likes
are shaded gold, the bigger ones labelled with their share of its search, and
its favourite outlined. The evaluation bar shows each side's chance of winning
in place of the search's score. A line under the board gives the chances, how
the game will most likely end and when, and the moves it would play. An evaluation bar beside the board shows who the engine thinks is
ahead: a captured bell or a snowman is worth about 0.9, and `W3` means a
forced win in three turns.

`npm run build:web` writes the whole game as one self-contained file,
`dist/web/index.html`, that you can open directly or host anywhere.

### In the terminal

In the terminal game you type moves like `bell c4` (hang your bell), `c3`
(snowball), `c3+` (snowman), `build a3-c3` (choose a row) and `gather c3`
(take a piece back). Type `help`, `moves`, `levels` or `rules` at any time.
`--first holly` lets Holly start.

## Using the engine

```ts
import { applyMove, createGame, parseMove, renderBoard, searchAgent } from './src/index.ts';

let state = createGame(); // Frost starts by hanging a bell
state = applyMove(state, parseMove('bell c4', 7)).state;
state = applyMove(state, parseMove('a4', 7)).state;

const computer = searchAgent({ depth: 2 });
const { state: next, events } = applyMove(state, computer(state));
console.log(events.map((e) => e.type)); // e.g. [ 'hung' ]
console.log(renderBoard(next));
```

- **State is immutable, plain JSON.** `applyMove` returns a new state and
  never changes the old one. That makes undo, saving and sending states over
  a network straightforward.
- **A turn can involve more than one decision.** The phase moves from `hang`
  (only when your bell is missing) to `place`, and sometimes to `choose`
  (pick a row to build or a piece to gather) before the turn passes.
  `legalMoves(state)` always lists exactly the valid choices, and
  `state.turn` says who makes them.
- **Events** describe what happened, in order, for animation or commentary:
  `hung`, `placed`, `pushed`, `fellOff`, `captured`, `scooped`, `built`,
  `gathered`, `turnEnded` and `gameOver`. `describeEvent` turns one into a
  sentence.
- **Diagrams.** `fromDiagram` builds a position from text, which is handy for
  tests and puzzles. `toDiagram` goes the other way.
- **Illegal moves** throw an `IllegalMoveError`.

### Settings

Pass any of these to `createGame`:

| Setting | Default | Meaning |
| --- | --- | --- |
| `layout` | the tree above | The board as rows of level numbers, top rank first; `-` is off the tree. |
| `pieces` | `8` | Snowballs each player starts with, and snowmen on the tree for a family win. |
| `bells` | `3` | Bells per player; capturing them all wins (`0` plays without bells). |
| `bellLevel` | `2` | The level bells hang on and can never be pushed above. |
| `lineLength` | `3` | Pieces in a row needed to build, and snowmen in a row needed for a parade. |
| `turnLimit` | `0` | Turns before the game is drawn (`0` means no limit). |

### Computer players

| Name | How it plays |
| --- | --- |
| `random` | Any legal move. |
| `greedy` | Looks one turn ahead. |
| `minimax[:depth]` | Alpha-beta search, two turns deep by default. |
| `timed[:ms]` | Searches one more turn at a time until its time is up: 1 s a move by default. The terminal game's opponent unless you pick another. |

Each is a function `(state) => move`, and `playMatch` runs a whole game
between two of them. They take a seeded random number generator, so a seed
replays a game exactly. Computer-only games in the CLI and in `selfplay`
use a 300-turn limit unless you pass `--turn-limit`.

### Analysis

`analyse(state, { maxDepth, timeMs, onDepth })` searches one more turn at a
time until it runs out of depth or time, and returns:

- `score`: the advantage, positive for Frost, where a captured bell is about
  0.9;
- `win`: a forced win, if the search found one, with the winner and how many
  of their turns it takes;
- `best` and `line`: the best move and the line of play it expects;
- `depth` and `nodes`.

`onDepth` reports each depth as it finishes.

The search runs on a fast copy of the rules (`src/core.ts`: typed arrays,
moves as integers). The tests play hundreds of random games through it and
through `engine.ts` side by side, and check every position, legal move and
score. With a transposition table and good move ordering, three turns ahead
takes 30–300 ms and four takes 0.1–3 s.

### Measuring and tuning the computer

```sh
npm run arena -- --a minimax:3 --b minimax:2 --games 100
npm run tune -- --games 2000 --out tuned.json
npm run arena -- --a minimax:3 --a-weights tuned.json --b minimax:3
```

- **`arena`** plays two players against each other. Every opening is random
  and is played twice, once with each player on each side. It prints the
  score and the rating difference it implies (Elo, with a 95% margin).
- **`tune`** fits the evaluation's 12 weights to results. It plays
  self-play games from random openings and records each position's features
  and how the game ended. Then it fits the weights so the score predicts the
  result, holding back a fifth of the games to check the fit. It also prints
  some facts about the games: how often the first player wins, how games end,
  and how long they last.

### The trained network

The master level plays a small network that learned the game by playing
itself (`train/`), trained for 1.5 hours on a rented GPU after a head start
from the alpha-beta engine. In its final tests it beat depth-4 search 34–5
(one draw) and the one-second-per-move engine 36–4.
[docs/neural-network-plan.md](docs/neural-network-plan.md) has the plan, the
pilot's results and what we want to learn from it.

`src/net.ts` runs the network and its search in TypeScript, from the file in
`models/`; `test/net.test.ts` checks it against outputs recorded by the Python
code. To play it in the terminal arena:

```
node scripts/arena.ts --a net:64 --model models/pilot-2026-12-14.ynet --b timed:1000 --games 20
```

## Project layout

```
src/
  types.ts      state, moves, events, config
  engine.ts     createGame, legalMoves, applyMove: all the rules
  board.ts      the tree's squares and levels, square names, rows
  config.ts     the default tree, settings and validation
  position.ts   fromDiagram / toDiagram
  notation.ts   formatMove / parseMove
  render.ts     text board, level map, status line, event commentary
  core.ts       the same rules on typed arrays, and the evaluation, for search
  search.ts     alpha-beta search with a transposition table
  ai.ts         random, greedy, minimax and timed players, analyse
  net.ts        the trained network and its search
  match.ts      playMatch
  rng.ts        seeded random numbers
  cli.ts        the terminal game
web/
  app.ts        the browser game: board, controls, game flow
  evalbar.ts    the evaluation bar
  engine-*.ts   the computer player and analysis, in a Web Worker
  contracts.ts  the interfaces between those parts
scripts/web.ts        serves or builds the browser game
scripts/selfplay.ts   computer-vs-computer statistics
scripts/arena.ts      strength matches between two players
scripts/tune.ts       fits the evaluation weights to self-play results
scripts/export-traces.ts, teacher-games.ts, move-server.ts
                      data for and from the Python training code
train/                self-play training for a network (Python, PyTorch)
models/               trained networks, exported by train/yule/export.py
docs/                 the plan for a self-taught network, and the pilot's results
test/                 node:test suites, one test per rule
```

## Status

Version 0.4: the rules are fully implemented and tested, and you can play them in
the terminal or the browser. The computer searches 10–20 times faster than in
0.3 and plays with evaluation weights fitted to self-play results.

In 2,000 games between two-turn searchers:
- 60% ended in a parade, 21% in a jingle and 13% in a family win;
- the first player won 59% of the decided games;
- games lasted 65 turns on average.

Each extra turn of lookahead wins most games against the depth below it. The
[network plan](docs/neural-network-plan.md) has the full numbers.
