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
  legalMoves,
  mulberry32,
  parseMove,
  renderBoard,
  renderStatus,
  resultText,
} from './index.ts';
import type { Agent, GameState, Move, Player } from './index.ts';

const USAGE = `Yule Jostle: a festive push-and-promote board game

Usage: node src/cli.ts [options]
  --frost <who>   human | random | greedy | minimax[:depth]   (default: human)
  --holly <who>   same choices                                 (default: minimax)
  --seed <n>      seed for the computer players (default: random)
  --size <n>      board size (default: 7)
  --quiet         print only the result (computer-only games)
  -h, --help      show this help`;

const MOVE_HELP = `Moves:  c3  place a snowball      c3+  place a snowman
        build a1-c1  choose a row to roll up   gather c3  take a piece back
Other:  board, moves, rules, help, quit`;

const RULES = `Place a piece; it jostles every neighbour one square away (unless blocked).
Snowballs can't push snowmen. Pieces pushed off the edge go back to their owner.
Three of your snowballs in a row roll up into a snowman (3 snowballs -> 1 snowman).
Win with three snowmen in a row, or by building your 4th snowman. See RULES.md.`;

async function main(): Promise<void> {
  const { values } = parseArgs({
    options: {
      frost: { type: 'string', default: 'human' },
      holly: { type: 'string', default: 'minimax' },
      seed: { type: 'string' },
      size: { type: 'string' },
      quiet: { type: 'boolean', default: false },
      help: { type: 'boolean', short: 'h', default: false },
    },
  });
  if (values.help) {
    console.log(USAGE);
    return;
  }

  const seed = values.seed === undefined ? Math.floor(Math.random() * 2 ** 32) : Number(values.seed);
  if (!Number.isFinite(seed)) throw new RangeError(`--seed must be a number`);
  const rng = mulberry32(seed);
  const specs: Record<Player, string> = { frost: values.frost, holly: values.holly };
  const agents: Partial<Record<Player, Agent>> = {};
  for (const player of PLAYERS) {
    if (specs[player] !== 'human') agents[player] = agentFromSpec(specs[player], rng);
  }

  let state = createGame(values.size === undefined ? {} : { size: Number(values.size) });
  const size = state.config.size;
  const hasHuman = PLAYERS.some((p) => specs[p] === 'human');
  const quiet = values.quiet && !hasHuman;
  const rl = hasHuman ? createInterface({ input: stdin, output: stdout, terminal: stdin.isTTY }) : null;
  const ask = rl ? lineReader(rl) : null;

  if (!quiet) {
    console.log(`Yule Jostle: Frost (${specs.frost}) vs Holly (${specs.holly}), seed ${seed}`);
    if (hasHuman) console.log(MOVE_HELP);
    console.log(`\n${renderBoard(state)}\n${renderStatus(state)}`);
  }

  try {
    while (state.phase.kind !== 'over') {
      const agent = agents[state.turn];
      const move = agent ? agent(state) : await askHuman(ask!, state);
      if (move === null) {
        console.log('Bye!');
        return;
      }
      const mover = state.turn === 'frost' ? 'Frost' : 'Holly';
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
  const size = state.config.size;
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
