/**
 * Export the fast core's tables and recorded games, so the Python copy of the
 * rules (train/yule) can be checked against this one, move for move.
 *
 *   node scripts/export-traces.ts --tables             writes train/yule/standard.json
 *   node scripts/export-traces.ts --games 1000         writes train/traces.jsonl.gz
 *
 * A trace file is JSON lines. A `core` line gives a ruleset's tables. Each
 * `game` line names its ruleset and gives the starting position and every
 * step: the legal moves, the move played and the position after it. Moves
 * are a mix of random ones and one-turn searches, so games reach captures,
 * builds and choices as well as early parades.
 */
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname } from 'node:path';
import { parseArgs } from 'node:util';
import { gzipSync } from 'node:zlib';
import { coreFor, createGame, fromState, legalCodes, mulberry32, play, searchAgent, encodeMove, toState } from '../src/index.ts';
import type { Config, Core, Pos } from '../src/index.ts';

/** The rulesets the traces cover: the standard tree and the variants the TypeScript cross-check uses. */
export const RULESETS: Record<string, Partial<Config>> = {
  standard: { turnLimit: 200 },
  noBells: { bells: 0, turnLimit: 200 },
  line4: { lineLength: 4, turnLimit: 200 },
  short: { turnLimit: 12 },
  small: { layout: ['- 3 3 3 -', '3 2 2 2 3', '3 2 1 2 3', '3 2 2 2 3', '- 3 3 3 -'], pieces: 5, turnLimit: 200 },
};

/** A ruleset's tables, as plain arrays. */
export function tables(core: Core) {
  return {
    config: core.config,
    size: core.size,
    n: core.n,
    squares: Array.from(core.squares),
    levels: Array.from(core.levels),
    maxLevel: core.maxLevel,
    neighbour: Array.from(core.neighbour),
    beyond: Array.from(core.beyond),
    lineLength: core.lineLength,
    windows: Array.from(core.windows),
    windowCount: core.windowCount,
    hangLevels: core.hangLevels.map((level) => Array.from(level)),
    moveCount: core.moveCount,
  };
}

export const posJson = (pos: Pos) => ({
  cells: Array.from(pos.cells),
  turn: pos.turn,
  turnNumber: pos.turnNumber,
  phase: pos.phase,
  winner: pos.winner,
  reason: pos.reason,
  options: pos.options.slice(),
});

export function traceGames(name: string, games: number, seed: number): string[] {
  const rng = mulberry32(seed);
  const lines: string[] = [];
  for (let g = 0; g < games; g++) {
    const state = createGame(RULESETS[name], rng() < 0.5 ? 'frost' : 'holly');
    const core = coreFor(state.config);
    const searcher = searchAgent({ depth: 1, rng });
    const searchShare = rng() * 0.8;
    let pos = fromState(core, state);
    const start = posJson(pos);
    const steps: [number[], number, ReturnType<typeof posJson>][] = [];
    while (pos.phase !== 3) {
      const legal = legalCodes(core, pos);
      const m =
        rng() < searchShare ? encodeMove(core, searcher(toState(core, pos))) : legal[Math.floor(rng() * legal.length)];
      pos = play(core, pos, m);
      steps.push([legal, m, posJson(pos)]);
    }
    lines.push(JSON.stringify({ type: 'game', ruleset: name, start, steps }));
  }
  return lines;
}

const isMain = process.argv[1]?.replace(/\\/g, '/').endsWith('scripts/export-traces.ts');
if (isMain) {
  const { values } = parseArgs({
    options: {
      tables: { type: 'boolean', default: false },
      games: { type: 'string', default: '1000' },
      seed: { type: 'string', default: '1' },
      out: { type: 'string' },
    },
  });
  if (values.tables) {
    const out = values.out ?? 'train/yule/standard.json';
    mkdirSync(dirname(out), { recursive: true });
    writeFileSync(out, JSON.stringify(tables(coreFor(createGame().config))) + '\n');
    console.log(`Wrote ${out}`);
  } else {
    const total = Number(values.games);
    const seed = Number(values.seed);
    const lines: string[] = [];
    const names = Object.keys(RULESETS);
    names.forEach((name, i) => {
      lines.push(JSON.stringify({ type: 'core', ruleset: name, ...tables(coreFor(createGame(RULESETS[name]).config)) }));
      // Most games on the standard tree; a tenth of them for each variant.
      const games = name === 'standard' ? Math.ceil(total * 0.6) : Math.ceil(total * 0.1);
      lines.push(...traceGames(name, games, seed * 100 + i));
    });
    const out = values.out ?? 'train/traces.jsonl.gz';
    mkdirSync(dirname(out), { recursive: true });
    writeFileSync(out, gzipSync(lines.join('\n') + '\n'));
    console.log(`Wrote ${out}: ${lines.filter((l) => l.startsWith('{"type":"game"')).length} games`);
  }
}
