/**
 * Games played by the alpha-beta engine, for giving the network a head start
 * (train/yule/teacher.py turns them into training samples).
 *
 *   node scripts/teacher-games.ts --depth 3 --games 1000 --seed 1 --out train/data/teacher-1.jsonl.gz
 *
 * Each game opens with `--random-turns` random turns on each side (a fresh
 * opening every game), then both sides search `--depth` turns ahead with the
 * tuned evaluation. A line per game: the start position, every move, and
 * which moves came from the search. Run several with different seeds to use
 * more cores.
 */
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname } from 'node:path';
import { parseArgs } from 'node:util';
import { gzipSync } from 'node:zlib';
import { coreFor, createGame, encodeMove, fromState, legalCodes, mulberry32, play, searchAgent, toState } from '../src/index.ts';
import { posJson } from './export-traces.ts';

const { values } = parseArgs({
  options: {
    depth: { type: 'string', default: '3' },
    games: { type: 'string', default: '100' },
    seed: { type: 'string', default: '1' },
    'random-turns': { type: 'string', default: '2' },
    'turn-limit': { type: 'string', default: '200' },
    out: { type: 'string' },
  },
});
const depth = Number(values.depth);
const games = Number(values.games);
const seed = Number(values.seed);
const randomTurns = Number(values['random-turns']);
const out = values.out ?? `train/data/teacher-d${depth}-${seed}.jsonl.gz`;
const rng = mulberry32(seed * 7_919 + 13);
const lines: string[] = [];
const start = performance.now();
for (let g = 0; g < games; g++) {
  const state = createGame({ turnLimit: Number(values['turn-limit']) }, rng() < 0.5 ? 'frost' : 'holly');
  const core = coreFor(state.config);
  const agent = searchAgent({ depth, rng });
  let pos = fromState(core, state);
  const first = posJson(pos);
  const moves: number[] = [];
  const searched: number[] = [];
  while (pos.phase !== 3) {
    const legal = legalCodes(core, pos);
    const random = pos.turnNumber < 2 * randomTurns;
    const m = random ? legal[Math.floor(rng() * legal.length)] : encodeMove(core, agent(toState(core, pos)));
    if (!random && legal.length > 1) searched.push(moves.length);
    moves.push(m);
    pos = play(core, pos, m);
  }
  lines.push(JSON.stringify({ start: first, moves, searched }));
}
mkdirSync(dirname(out), { recursive: true });
writeFileSync(out, gzipSync(lines.join('\n') + '\n'));
console.log(`Wrote ${out}: ${games} games at depth ${depth} in ${((performance.now() - start) / 1000).toFixed(0)} s`);
