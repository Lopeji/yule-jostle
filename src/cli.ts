#!/usr/bin/env node
import { stdin, stdout } from 'node:process';
import { createInterface } from 'node:readline/promises';
import type { Interface } from 'node:readline/promises';
import { parseArgs } from 'node:util';
import {
  IllegalMoveError,
  PLAYERS,
  agentFromSpec,
  applyMove,
  createGame,
  describeEvent,
  formatMove,
  geometryFor,
  legalMoves,
  mulberry32,
  parseMove,
  renderBoard,
  renderLevels,
  renderStatus,
  resultText,
} from './index.ts';
import type { Agent, GameState, Move, Player } from './index.ts';

const USAGE = `Yule Jostle: a festive push-and-promote board game

Usage: node src/cli.ts [options]
  --frost <who>        human | random | greedy | minimax[:depth] | timed[:ms]   (default: human)
  --holly <who>        same choices                     (default: timed, i.e. 1 s a move)
  --first <player>     frost | holly                                (default: frost)
  --seed <n>           seed for the computer players (default: random)
  --turn-limit <n>     draw after n turns (default: none, or 300 for computer-only games)
  --quiet              print only the result (computer-only games)
  -h, --help           show this help`;

const MOVE_HELP = `Moves:  c3  place a snowball        c3+  place a snowman
        bell c4  hang your bell       build a1-c1  choose a row   gather c3  take a piece back
Other:  board, levels, moves, rules, help, quit`;

const RULES = `Hang your bell first if none of yours is on the tree. Then place a snowball or snowman:
it jostles every neighbour one square away (snowballs can't move snowmen; blocked pushes
stay put; pushes never chain). Pieces knocked off the tree go back to their owner; knock
off an opposing bell and you capture it. A snowman pushed onto a bell scoops it up.
Three of your pieces in a row go back to your supply as snowmen. With all 8 pieces on the
tree, take one back the same way. Win with 3 snowmen in a row, 8 snowmen on the tree, or
by capturing all 3 opposing bells. See RULES.md.`;

async function main(): Promise<void> {
  const { values } = parseArgs({
    options: {
      frost: { type: 'string', default: 'human' },
      holly: { type: 'string', default: 'timed' },
      first: { type: 'string', default: 'frost' },
      seed: { type: 'string' },
      'turn-limit': { type: 'string' },
      quiet: { type: 'boolean', default: false },
      help: { type: 'boolean', short: 'h', default: false },
    },
  });
  if (values.help) {
    console.log(USAGE);
    return;
  }

  const seed = values.seed === undefined ? Math.floor(Math.random() * 2 ** 32) : Number(values.seed);
  if (!Number.isFinite(seed)) throw new RangeError('--seed must be a number');
  const first = values.first;
  if (first !== 'frost' && first !== 'holly') throw new RangeError('--first must be frost or holly');
  const rng = mulberry32(seed);
  const specs: Record<Player, string> = { frost: values.frost, holly: values.holly };
  const agents: Partial<Record<Player, Agent>> = {};
  for (const player of PLAYERS) {
    if (specs[player] !== 'human') agents[player] = agentFromSpec(specs[player], rng);
  }
  const hasHuman = PLAYERS.some((p) => specs[p] === 'human');
  const turnLimit = values['turn-limit'] === undefined ? (hasHuman ? 0 : 300) : Number(values['turn-limit']);

  let state = createGame({ turnLimit }, first);
  const size = geometryFor(state.config).size;
  const quiet = values.quiet && !hasHuman;
  const rl = hasHuman ? createInterface({ input: stdin, output: stdout, terminal: stdin.isTTY }) : null;
  const ask = rl ? lineReader(rl) : null;

  if (!quiet) {
    console.log(`Yule Jostle: Frost (${specs.frost}) vs Holly (${specs.holly}), seed ${seed}`);
    if (hasHuman) console.log(`${MOVE_HELP}\n\nThe tree's levels (1 is the top; bells hang on 2):\n${renderLevels(state)}`);
    console.log(`\n${renderBoard(state)}\n${renderStatus(state)}`);
  }

  try {
    while (state.phase.kind !== 'over') {
      const agent = agents[state.turn];
      const mover = state.turn === 'frost' ? 'Frost' : 'Holly';
      const move = agent ? agent(state) : await askHuman(ask!, state);
      if (move === null) {
        console.log('Bye!');
        return;
      }
      const { state: next, events } = applyMove(state, move);
      state = next;
      if (quiet) continue;
      if (agent) console.log(`\n${mover} plays ${formatMove(move, size)}`);
      for (const event of events) {
        const line = describeEvent(event, size);
        if (line) console.log(`  ${line}`);
      }
      console.log(`\n${renderBoard(state)}\n${renderStatus(state)}`);
    }
  } finally {
    rl?.close();
  }
  if (quiet) console.log(resultText(state));
}

/** Reads one line at a time. Lines that arrive early (piped input) are buffered, not dropped. */
function lineReader(rl: Interface): (prompt: string) => Promise<string | null> {
  const lines = rl[Symbol.asyncIterator]();
  return async (prompt) => {
    stdout.write(prompt);
    const { value, done } = await lines.next();
    if (done) return null;
    if (!stdin.isTTY) stdout.write(`${value}\n`); // echo piped input so transcripts read well
    return value;
  };
}

async function askHuman(ask: (prompt: string) => Promise<string | null>, state: GameState): Promise<Move | null> {
  const size = geometryFor(state.config).size;
  const options = () => legalMoves(state).map((m) => formatMove(m, size)).join(', ');
  if (state.phase.kind !== 'place') console.log(`Options: ${options()}`);

  for (;;) {
    const line = await ask(`${state.turn}> `);
    if (line === null) return null; // input closed
    const input = line.trim();
    switch (input.toLowerCase()) {
      case '':
        continue;
      case 'quit':
      case 'exit':
        return null;
      case 'help':
        console.log(MOVE_HELP);
        continue;
      case 'rules':
        console.log(RULES);
        continue;
      case 'board':
        console.log(`${renderBoard(state)}\n${renderStatus(state)}`);
        continue;
      case 'levels':
        console.log(renderLevels(state));
        continue;
      case 'moves':
        console.log(options());
        continue;
    }
    try {
      const move = parseMove(input, size);
      applyMove(state, move); // throws if illegal
      return move;
    } catch (err) {
      if (err instanceof SyntaxError || err instanceof RangeError || err instanceof IllegalMoveError) {
        console.log(err.message);
        continue;
      }
      throw err;
    }
  }
}

main().catch((err: unknown) => {
  console.error(err instanceof Error ? err.message : err);
  process.exitCode = 1;
});
