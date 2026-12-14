import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createGame, isGameOver, legalMoves, applyMove, makeConfig, DEFAULT_CONFIG, coreFor } from '../src/index.ts';
import type { Pos } from '../src/index.ts';
import { consideredVisits, loadNetwork, netSearch, networkMove } from '../src/net.ts';

const fixtures = JSON.parse(readFileSync(new URL('./fixtures/net-golden.json', import.meta.url), 'utf8')) as {
  model: string;
  simulations: number;
  maxConsidered: number;
  cVisit: number;
  cScale: number;
  cases: {
    pos: { cells: number[]; turn: number; turnNumber: number; phase: number; winner: number; reason: number; options: number[] };
    logits: number[];
    value: number;
    outcome: number[];
    turns: number;
    search: { move: number; legal: number[]; policy: number[]; value: number };
  }[];
};
const net = loadNetwork(readFileSync(new URL(`../models/${fixtures.model}`, import.meta.url)));
const core = coreFor(DEFAULT_CONFIG);
const toPos = (j: (typeof fixtures.cases)[number]['pos']): Pos => ({ ...j, cells: Int8Array.from(j.cells), options: [...j.options] });

test('the network gives the outputs the Python side recorded', () => {
  for (const c of fixtures.cases) {
    const out = net.evaluate(core, toPos(c.pos));
    let worst = 0;
    c.logits.forEach((v, i) => (worst = Math.max(worst, Math.abs(v - out.logits[i]))));
    assert.ok(worst < 2e-3, `logits differ by ${worst}`);
    assert.ok(Math.abs(out.value - c.value) < 1e-3, `value ${out.value} vs ${c.value}`);
    const top = Math.max(...c.outcome);
    const e = c.outcome.map((x) => Math.exp(x - top));
    const sum = e.reduce((a, b) => a + b, 0);
    Object.values(out.outcome).forEach((p, i) => assert.ok(Math.abs(p - e[i] / sum) < 1e-3));
    assert.ok(Math.abs(out.turnsLeft / 100 - c.turns) < 1e-3);
  }
});

test('the search picks the moves the Python search picked', () => {
  for (const c of fixtures.cases) {
    const r = netSearch(core, toPos(c.pos), net, {
      simulations: fixtures.simulations, maxConsidered: fixtures.maxConsidered, cVisit: fixtures.cVisit, cScale: fixtures.cScale,
    });
    assert.deepEqual(r.legal, c.search.legal);
    assert.equal(r.move, c.search.move);
    r.policy.forEach((p, i) => assert.ok(Math.abs(p - c.search.policy[i]) < 1e-3, `policy differs at ${i}`));
    assert.ok(Math.abs(r.value - c.search.value) < 1e-3);
  }
});

test('sequential halving visits as in the Python search', () => {
  assert.deepEqual(consideredVisits(4, 8), [0, 0, 0, 0, 1, 1, 2, 2]);
  assert.deepEqual(consideredVisits(1, 3), [0, 1, 2]);
});

test('the network plays the standard rules only, with any turn limit', () => {
  assert.ok(net.supports(DEFAULT_CONFIG));
  assert.ok(net.supports(makeConfig({ turnLimit: 50 })));
  assert.ok(!net.supports(makeConfig({ lineLength: 4 })));
  assert.throws(() => networkMove(net, createGame({ lineLength: 4 }), 8), /standard rules/);
});

test('the network plays legal moves through a game', () => {
  let state = createGame();
  for (let i = 0; i < 40 && !isGameOver(state); i++) {
    const move = networkMove(net, state, 4);
    assert.ok(legalMoves(state).some((m) => JSON.stringify(m) === JSON.stringify(move)));
    state = applyMove(state, move).state;
  }
});
