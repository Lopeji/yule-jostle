/**
 * Tune the evaluation weights from self-play results ("Texel" tuning).
 *
 *   node scripts/tune.ts --games 3000 --depth 2 --out tuned.json
 *
 * 1. Play games between search players, starting from random openings.
 * 2. At the start of every turn, record the position's features (from
 *    Frost's side) and how the game ended for Frost: 1, ½ or 0.
 * 3. Fit the weights so that sigmoid(evaluation / K) predicts the result,
 *    starting from the current weights and holding a fifth of the games back
 *    to check the fit. K is fixed first so the score's scale stays the same.
 *
 * Prints the fitted weights and some facts about the games.
 */
import { writeFileSync } from 'node:fs';
import { parseArgs } from 'node:util';
import {
  FEATURES,
  HAND_WEIGHTS,
  applyMove,
  coreFor,
  createGame,
  evalFeatures,
  fromState,
  legalMoves,
  mulberry32,
  pick,
  searchAgent,
} from '../src/index.ts';
import type { EvalWeights, GameState, Player } from '../src/index.ts';

interface Sample {
  x: Float64Array;
  y: number;
  game: number;
}

export interface GameFacts {
  games: number;
  firstPlayerWins: number;
  draws: number;
  reasons: Record<string, number>;
  averageTurns: number;
}

export function generate(games: number, depth: number, randomTurns: number, seed: number, weights?: EvalWeights) {
  const samples: Sample[] = [];
  const facts: GameFacts = { games, firstPlayerWins: 0, draws: 0, reasons: {}, averageTurns: 0 };
  const rng = mulberry32(seed);
  for (let g = 0; g < games; g++) {
    const first: Player = g % 2 === 0 ? 'frost' : 'holly';
    let state: GameState = createGame({ turnLimit: 200 }, first);
    const core = coreFor(state.config);
    const agent = searchAgent({ depth, rng, weights });
    const recorded: Float64Array[] = [];
    let lastTurn = -1;
    while (state.phase.kind !== 'over') {
      const random = state.turnNumber < 2 * randomTurns;
      if (!random && state.turnNumber !== lastTurn) {
        recorded.push(evalFeatures(core, fromState(core, state), 0).slice());
        lastTurn = state.turnNumber;
      }
      state = applyMove(state, random ? pick(legalMoves(state), rng) : agent(state)).state;
    }
    const { phase } = state;
    const y = phase.winner === null ? 0.5 : phase.winner === 'frost' ? 1 : 0;
    for (const x of recorded) samples.push({ x, y, game: g });
    facts.averageTurns += state.turnNumber / games;
    facts.reasons[phase.reason] = (facts.reasons[phase.reason] ?? 0) + 1;
    if (phase.winner === null) facts.draws++;
    else if (phase.winner === first) facts.firstPlayerWins++;
  }
  return { samples, facts };
}

const sigmoid = (z: number) => 1 / (1 + Math.exp(-z));

function loss(samples: readonly Sample[], w: Float64Array, K: number): number {
  let total = 0;
  for (const { x, y } of samples) {
    let z = 0;
    for (let i = 0; i < w.length; i++) z += w[i] * x[i];
    const p = sigmoid(z / K);
    total += (y - p) ** 2;
  }
  return total / samples.length;
}

/** Fit weights by Adam on the mean squared error, pulled gently towards the starting weights. */
export function fit(train: readonly Sample[], start: EvalWeights, K: number, steps = 3000) {
  const w0 = Float64Array.from(FEATURES, (f) => start[f]);
  const w = w0.slice();
  const m = new Float64Array(w.length);
  const v = new Float64Array(w.length);
  const grad = new Float64Array(w.length);
  const scale = Float64Array.from(w0, (x) => Math.max(Math.abs(x), 1));
  const lr = 0.01;
  const pull = 1e-4;
  for (let t = 1; t <= steps; t++) {
    grad.fill(0);
    for (const { x, y } of train) {
      let z = 0;
      for (let i = 0; i < w.length; i++) z += w[i] * x[i];
      const p = sigmoid(z / K);
      const g = (-2 * (y - p) * p * (1 - p)) / K;
      for (let i = 0; i < w.length; i++) grad[i] += g * x[i];
    }
    for (let i = 0; i < w.length; i++) {
      // Work in units of each weight's starting size, so big and small weights learn at the same pace.
      const gi = (grad[i] / train.length) * scale[i] + (pull * (w[i] - w0[i])) / scale[i];
      m[i] = 0.9 * m[i] + 0.1 * gi;
      v[i] = 0.999 * v[i] + 0.001 * gi * gi;
      const mh = m[i] / (1 - 0.9 ** t);
      const vh = v[i] / (1 - 0.999 ** t);
      w[i] -= lr * scale[i] * (mh / (Math.sqrt(vh) + 1e-12));
    }
  }
  return Object.fromEntries(FEATURES.map((f, i) => [f, Math.round(w[i] * 10) / 10])) as unknown as EvalWeights;
}

const isMain = process.argv[1]?.replace(/\\/g, '/').endsWith('scripts/tune.ts');
if (isMain) {
  const { values } = parseArgs({
    options: {
      games: { type: 'string', default: '3000' },
      depth: { type: 'string', default: '2' },
      'random-turns': { type: 'string', default: '3' },
      seed: { type: 'string', default: '1' },
      out: { type: 'string' },
    },
  });
  const t = performance.now();
  const { samples, facts } = generate(Number(values.games), Number(values.depth), Number(values['random-turns']), Number(values.seed));
  console.log(`Played ${facts.games} games at depth ${values.depth} in ${((performance.now() - t) / 1000).toFixed(0)} s: ${samples.length} positions`);
  const decided = facts.games - facts.draws;
  console.log(
    `First player won ${facts.firstPlayerWins} of ${decided} decided games (${((100 * facts.firstPlayerWins) / Math.max(decided, 1)).toFixed(1)}%), ` +
      `${facts.draws} draws, ${facts.averageTurns.toFixed(1)} turns a game. Wins by: ${JSON.stringify(facts.reasons)}`,
  );

  const train = samples.filter((s) => s.game % 5 !== 0);
  const test = samples.filter((s) => s.game % 5 === 0);
  const hand = Float64Array.from(FEATURES, (f) => HAND_WEIGHTS[f]);
  let K = 100;
  let best = Infinity;
  for (let k = 20; k <= 2000; k *= 1.05) {
    const l = loss(train, hand, k);
    if (l < best) [best, K] = [l, k];
  }
  console.log(`Scale K = ${K.toFixed(0)}. Hand weights: train ${loss(train, hand, K).toFixed(5)}, held-out ${loss(test, hand, K).toFixed(5)}`);
  const tuned = fit(train, HAND_WEIGHTS, K);
  const tw = Float64Array.from(FEATURES, (f) => tuned[f]);
  console.log(`Tuned weights: train ${loss(train, tw, K).toFixed(5)}, held-out ${loss(test, tw, K).toFixed(5)}`);
  console.log(FEATURES.map((f) => `  ${f.padEnd(14)} ${String(HAND_WEIGHTS[f]).padStart(6)} → ${tuned[f]}`).join('\n'));
  console.log(JSON.stringify(tuned));
  if (values.out !== undefined) {
    writeFileSync(values.out, JSON.stringify(tuned, null, 2) + '\n');
    console.log(`Wrote ${values.out}`);
  }
}
