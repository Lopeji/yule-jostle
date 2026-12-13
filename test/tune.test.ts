import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { FEATURES, HAND_WEIGHTS, mulberry32 } from '../src/index.ts';
import type { EvalWeights } from '../src/index.ts';
import { fit, generate } from '../scripts/tune.ts';

describe('evaluation tuning', () => {
  it('records one sample per turn and sums the game facts', () => {
    const { samples, facts } = generate(4, 1, 2, 5);
    assert.equal(facts.games, 4);
    const ended = Object.values(facts.reasons).reduce((a, b) => a + b, 0);
    assert.equal(ended, 4);
    assert.ok(samples.length > 0);
    for (const s of samples) {
      assert.equal(s.x.length, FEATURES.length);
      assert.ok([0, 0.5, 1].includes(s.y));
    }
  });

  it('moves the weights towards ones that predict the results', () => {
    // Results drawn from a known set of weights, where snowmen count for far more than the hand weights say.
    const truth: EvalWeights = { ...HAND_WEIGHTS, snowman: 150, captured: 50 };
    const K = 200;
    const rng = mulberry32(3);
    const samples = Array.from({ length: 2000 }, (_, game) => {
      const x = Float64Array.from(FEATURES, () => Math.round((rng() - 0.5) * 4));
      const z = FEATURES.reduce((sum, f, i) => sum + truth[f] * x[i], 0);
      return { x, y: rng() < 1 / (1 + Math.exp(-z / K)) ? 1 : 0, game };
    });
    const tuned = fit(samples, HAND_WEIGHTS, K, 600);
    assert.ok(tuned.snowman > HAND_WEIGHTS.snowman + 40, `snowman ${tuned.snowman}`);
    assert.ok(tuned.captured < HAND_WEIGHTS.captured - 40, `captured ${tuned.captured}`);
  });
});
