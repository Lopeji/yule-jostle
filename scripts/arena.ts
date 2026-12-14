/**
 * Measure how much stronger one computer player is than another.
 *
 *   node scripts/arena.ts --a minimax:3 --b minimax:2 --games 100
 *   node scripts/arena.ts --a minimax:3 --a-weights tuned.json --b minimax:3
 *   node scripts/arena.ts --a net:64 --model models/pilot-2026-12-14.ynet --b timed:1000 --games 20
 *
 * Each pair of games starts from the same random opening (both sides play
 * `randomTurns` random turns), once with each player on each side, so the
 * games differ from each other and neither side's luck decides the result. Prints wins, draws, the score and
 * the rating difference it implies (Elo, with a 95% margin).
 */
import { readFileSync } from 'node:fs';
import { parseArgs } from 'node:util';
import { agentFromSpec, applyMove, createGame, legalMoves, mulberry32, pick, winnerOf } from '../src/index.ts';
import type { Agent, EvalWeights, Player, Rng } from '../src/index.ts';
import { loadNetwork, networkMove } from '../src/net.ts';
import type { Network } from '../src/net.ts';

export interface ArenaResult {
  games: number;
  wins: number;
  draws: number;
  losses: number;
  /** Fraction of points won by A (a draw is half a point). */
  score: number;
  elo: number;
  /** Half-width of the 95% interval for `elo`. */
  margin: number;
  averageTurns: number;
}

export function arena(
  a: (rng: () => number) => Agent,
  b: (rng: () => number) => Agent,
  games: number,
  { turnLimit = 300, randomTurns = 2, first = 0 } = {},
): ArenaResult {
  let wins = 0;
  let draws = 0;
  let turns = 0;
  for (let g = first; g < first + games; g++) {
    const seed = Math.floor(g / 2) + 1;
    const aPlays: Player = g % 2 === 0 ? 'frost' : 'holly';
    const agents = { frost: null as Agent | null, holly: null as Agent | null };
    agents[aPlays] = a(mulberry32(seed * 2));
    agents[aPlays === 'frost' ? 'holly' : 'frost'] = b(mulberry32(seed * 2 + 1));
    const opening = mulberry32(seed * 7919);
    let state = createGame({ turnLimit });
    while (state.phase.kind !== 'over') {
      const agent = state.turnNumber < 2 * randomTurns ? (s: typeof state) => pick(legalMoves(s), opening) : agents[state.turn]!;
      state = applyMove(state, agent(state)).state;
    }
    turns += state.turnNumber;
    const winner = winnerOf(state);
    if (winner === null) draws++;
    else if (winner === aPlays) wins++;
  }
  const losses = games - wins - draws;
  const score = (wins + draws / 2) / games;
  const clamp = (p: number) => Math.min(Math.max(p, 0.5 / games), 1 - 0.5 / games);
  const elo = (p: number) => -400 * Math.log10(1 / clamp(p) - 1);
  const se = Math.sqrt((clamp(score) * (1 - clamp(score))) / games);
  return {
    games,
    wins,
    draws,
    losses,
    score,
    elo: elo(score),
    margin: (elo(score + 1.96 * se) - elo(score - 1.96 * se)) / 2,
    averageTurns: turns / games,
  };
}

const isMain = process.argv[1]?.replace(/\\/g, '/').endsWith('scripts/arena.ts');
if (isMain) {
  const { values } = parseArgs({
    options: {
      a: { type: 'string', default: 'minimax:3' },
      b: { type: 'string', default: 'minimax:2' },
      games: { type: 'string', default: '100' },
      'turn-limit': { type: 'string', default: '300' },
      'random-turns': { type: 'string', default: '2' },
      'a-weights': { type: 'string' },
      'b-weights': { type: 'string' },
      model: { type: 'string' },
      first: { type: 'string', default: '0' },
    },
  });
  // `net[:simulations]` plays the network in --model.
  let net: Network | undefined;
  const player = (spec: string, rng: Rng, w?: EvalWeights): Agent => {
    const [name, arg] = spec.split(':');
    if (name !== 'net') return agentFromSpec(spec, rng, w);
    if (values.model === undefined) throw new Error('net players need --model');
    net ??= loadNetwork(readFileSync(values.model));
    const simulations = Number(arg ?? 64);
    return (state) => networkMove(net!, state, simulations);
  };
  const weights = (file?: string) => (file === undefined ? undefined : (JSON.parse(readFileSync(file, 'utf8')) as EvalWeights));
  const aWeights = weights(values['a-weights']);
  const bWeights = weights(values['b-weights']);
  const t = performance.now();
  const r = arena(
    (rng) => player(values.a, rng, aWeights),
    (rng) => player(values.b, rng, bWeights),
    Number(values.games),
    { turnLimit: Number(values['turn-limit']), randomTurns: Number(values['random-turns']), first: Number(values.first) },
  );
  const sign = r.elo >= 0 ? '+' : '';
  const label = (spec: string, file?: string) => (file === undefined ? spec : `${spec} (${file})`);
  console.log(`${label(values.a, values['a-weights'])} vs ${label(values.b, values['b-weights'])}: ${r.wins} wins, ${r.draws} draws, ${r.losses} losses in ${r.games} games`);
  console.log(
    `score ${(100 * r.score).toFixed(1)}%  ·  ${sign}${r.elo.toFixed(0)} ± ${r.margin.toFixed(0)} Elo  ·  ` +
      `${r.averageTurns.toFixed(1)} turns a game  ·  ${((performance.now() - t) / 1000).toFixed(1)} s`,
  );
}
