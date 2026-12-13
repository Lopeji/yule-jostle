# Yule Jostle

A festive push-and-promote board game for two players, and a small
TypeScript engine to play it with.

Placing a snowball jostles every piece around it one square away. Line up
three of your snowballs and they roll together into a snowman. Win by lining
up three snowmen (a **parade**) or by building four of them (a **family**).

```
   a b c d e f g
7  . . . . . . .  7
6  o . x . . . x  6
5  . x . . . . .  5
4  . . x ^ o . .  4
3  . . . . . . .  3
2  o . . . o . .  2
1  x o . . o . .  1
   a b c d e f g
Frost (o/O)  supply: 6 snowballs, 0 snowmen  ·  built 0
Holly (x/X)  supply: 4 snowballs, 1 snowman  ·  built 1
Turn 19: Frost to place a piece
```

The full rules are in [RULES.md](RULES.md).

## Quick start

You need Node.js 22.18 or newer. Node runs the TypeScript directly, so there
is no build step.

```sh
npm install
npm run play                                   # you play Frost against the computer
npm run play -- --frost greedy --holly minimax --seed 7   # watch the computer play itself
npm run selfplay -- --games 50 --frost minimax --holly greedy
npm run check                                  # typecheck + tests
```

In the terminal game you type moves like `c3` (snowball), `c3+` (snowman),
`build a1-c1` and `gather c3`. Type `help`, `moves` or `rules` at any time.

## Using the engine

```ts
import { applyMove, createGame, parseMove, renderBoard, searchAgent } from './src/index.ts';

let state = createGame(); // or createGame({ size: 9, snowballs: 15 })
state = applyMove(state, parseMove('c3', state.config.size)).state;

const computer = searchAgent({ depth: 2 });
const { state: next, events } = applyMove(state, computer(state));
console.log(events); // placed, pushed, fellOff, built, gathered, turnEnded, gameOver
console.log(renderBoard(next));
```

- **State is immutable, plain JSON.** `applyMove` returns a new state and
  never changes the old one. That makes undo, saving and sending states over
  a network straightforward.
- **A turn can involve more than one decision.** After placing, the phase may
  become `build` (choose which row to roll up) or `gather` (choose a piece to
  take back) before the turn passes. `legalMoves(state)` always lists exactly
  the valid choices, and `state.turn` says who makes them.
- **Events** describe what happened, in order, for animation or commentary.
  `describeEvent` turns one into a sentence.
- **Diagrams.** `fromDiagram` builds a position from text, which is handy for
  tests and puzzles. `toDiagram` goes the other way.
- **Illegal moves** throw an `IllegalMoveError`.

### Settings

Pass any of these to `createGame`:

| Setting | Default | Meaning |
| --- | --- | --- |
| `size` | `7` | The board is size × size (3–26). |
| `trees` | `['d4']` | Obstacle squares. Defaults to the centre on odd boards, none on even ones. |
| `snowballs` | `12` | Snowballs per player. |
| `lineLength` | `3` | Row length for building and parades; also the snowball cost of a snowman. |
| `snowmenToWin` | `4` | Snowmen to build for a family win (`0` turns it off). |
| `turnLimit` | `200` | Turns before the game is drawn (`0` turns it off). |

### Computer players

| Name | How it plays |
| --- | --- |
| `random` | Any legal move. |
| `greedy` | Looks one turn ahead. |
| `minimax[:depth]` | Alpha-beta search, two turns deep by default. |

Each is a function `(state) => move`, and `playMatch` runs a whole game
between two of them. They take a seeded random number generator, so a seed
replays a game exactly.

## Project layout

```
src/
  types.ts      state, moves, events, config
  engine.ts     createGame, legalMoves, applyMove: all the rules
  board.ts      coordinates, square names, rows
  config.ts     defaults and validation
  position.ts   fromDiagram / toDiagram
  notation.ts   formatMove / parseMove
  render.ts     text board, status line, event commentary
  ai.ts         random, greedy and minimax players
  match.ts      playMatch
  rng.ts        seeded random numbers
  cli.ts        the terminal game
scripts/selfplay.ts   computer-vs-computer statistics
test/                 node:test suites, one test per rule
```

## Status

Version 0.1. The rules are fully implemented and tested, but no human has
playtested them yet. In computer games, most wins come from building a
family, and parades are rare. Changing the settings is the quickest way to
experiment.
