// Play many computer-vs-computer games and report the results.
// Usage: node scripts/selfplay.ts [--games 20] [--frost greedy] [--holly random] [--seed 1] [--turn-limit 300]
import { parseArgs } from 'node:util';
import { agentFromSpec, mulberry32, playMatch } from '../src/index.ts';

const { values } = parseArgs({
  options: {
    games: { type: 'string', default: '20' },
    frost: { type: 'string', default: 'greedy' },
    holly: { type: 'string', default: 'random' },
    seed: { type: 'string', default: '1' },
    'turn-limit': { type: 'string', default: '300' },
  },
});

const games = Number(values.games);
const firstSeed = Number(values.seed);
const config = { turnLimit: Number(values['turn-limit']) };
const tally = new Map<string, number>();
let totalTurns = 0;
const started = performance.now();

for (let g = 0; g < games; g++) {
  const rng = mulberry32(firstSeed + g);
  const agents = { frost: agentFromSpec(values.frost, rng), holly: agentFromSpec(values.holly, rng) };
  const { state } = playMatch(agents, { config });
  if (state.phase.kind !== 'over') throw new Error('Game did not finish');
  const key = state.phase.winner === null ? `draw (${state.phase.reason})` : `${state.phase.winner} (${state.phase.reason})`;
  tally.set(key, (tally.get(key) ?? 0) + 1);
  totalTurns += state.turnNumber;
}

const seconds = (performance.now() - started) / 1000;
console.log(`Frost: ${values.frost}   Holly: ${values.holly}   games: ${games}   seeds: ${firstSeed}–${firstSeed + games - 1}`);
for (const [key, count] of [...tally].sort((a, b) => b[1] - a[1])) {
  console.log(`  ${key.padEnd(18)} ${String(count).padStart(4)}`);
}
console.log(`Average length: ${(totalTurns / games).toFixed(1)} turns   (${seconds.toFixed(1)}s)`);
