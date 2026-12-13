/**
 * Games played by the alpha-beta search, for pre-training the network (train/yule/pretrain.py).
 *
 *   node scripts/teacher-games.ts --games 2000 --depth 2 --out train/teacher.jsonl.gz
 *
 * One JSON line per game: {first, moves, random}. `moves` are the move codes
 * played, in order; `random` is how many of them were random opening moves
 * (both players play `--random-turns` random turns). Every later move is the
 * search's choice, which is the policy target. Python replays the moves with
 * its own copy of the rules to get the positions.
 */
import { writeFileSync } from 'node:fs';
import { parseArgs } from 'node:util';
import { gzipSync } from 'node:zlib';
import { coreFor, createGame, encodeMove, fromState, legalCodes, mulberry32, play, searchAgent, toState } from '../src/index.ts';

const { values } = parseArgs({
  options: {
    games: { type: 'string', default: '1000' },
    depth: { type: 'string', default: '2' },
    'random-turns': { type: 'string', default: '3' },
    'turn-limit': { type: 'string', default: '200' },
    seed: { type: 'string', default: '1' },
    out: { type: 'string', default: 'train/teacher.jsonl.gz' },
  },
});

const games = Number(values.games);
const depth = Number(values.depth);
const randomTurns = Number(values['random-turns']);
const rng = mulberry32(Number(values.seed));
const lines: string[] = [];
const started = Date.now();
for (let g = 0; g < games; g++) {
  const first = rng() < 0.5 ? 0 : 1;
  const state = createGame({ turnLimit: Number(values['turn-limit']) }, first === 0 ? 'frost' : 'holly');
  const core = coreFor(state.config);
  const agent = searchAgent({ depth, rng });
  let pos = fromState(core, state);
  const moves: number[] = [];
  let random = 0;
  while (pos.phase !== 3) {
    const legal = legalCodes(core, pos);
    let m: number;
    if (pos.turnNumber < 2 * randomTurns) {
      m = legal[Math.floor(rng() * legal.length)];
      random++;
    } else {
      m = encodeMove(core, agent(toState(core, pos)));
    }
    pos = play(core, pos, m);
    moves.push(m);
  }
  lines.push(JSON.stringify({ first, moves, random }));
  if ((g + 1) % 100 === 0) console.error(`${g + 1}/${games} games, ${((Date.now() - started) / 1000).toFixed(0)} s`);
}
writeFileSync(values.out!, gzipSync(lines.join('\n') + '\n'));
console.log(`Wrote ${values.out}: ${games} games`);
