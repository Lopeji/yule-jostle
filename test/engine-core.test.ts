import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { afterEach, beforeEach, describe, test } from 'node:test';
import { applyMove, createGame, fromDiagram, legalMoves, mulberry32 } from '../src/index.ts';
import type { GameState, Move } from '../src/index.ts';
import type { Level } from '../web/contracts.ts';
import { createEngine } from '../web/engine-client.ts';
import { chooseMove, coachPosition, handleRequest, setNetwork } from '../web/engine-core.ts';
import { loadNetwork } from '../src/net.ts';
import type { EngineRequest, WorkerMessage } from '../web/engine-core.ts';
import { place } from './helpers.ts';

const EMPTY = [
  '- - . . . - -',
  '- . . . . . -',
  '. . . . . . .',
  '. . . . . . .',
  '. . . . . . .',
  '- . . . . . -',
  '- - . . . - -',
];

function tree(rows: Record<number, string>): string[] {
  return EMPTY.map((row, i) => rows[i] ?? row);
}

// Master without the network plays as hard; with it, see 'master plays the trained network'.
const LEVELS: readonly Level[] = ['easy', 'medium', 'hard', 'master'];

function positions(): Record<string, GameState> {
  const fresh = createGame();
  return {
    'a fresh game (hang a bell)': fresh,
    'the first placement': applyMove(fresh, legalMoves(fresh)[0]).state,
    'a mid-game placement': fromDiagram(tree({ 2: '. . f . x . .', 4: '. o . . h . .' })),
    'a choice of rows to build': place(
      fromDiagram(tree({ 3: 'f . . . . . .', 4: '. . . . o . .', 5: '- . . . o . -', 6: '- - o o . - -' })),
      'e1',
    ).state,
  };
}

/** Frost wins by placing a snowman on e1. */
const winThisTurn = () =>
  fromDiagram(tree({ 3: '. . . . . . f', 6: '- - O O . - -' }), { supply: { frost: { snowball: 5, snowman: 1 } } });

function assertLegal(state: GameState, move: Move): void {
  assert.ok(
    legalMoves(state).some((legal) => JSON.stringify(legal) === JSON.stringify(move)),
    `${JSON.stringify(move)} is not legal`,
  );
}

describe('engine core', () => {
  test('the positions cover each kind of decision', () => {
    assert.deepEqual(
      Object.values(positions()).map((state) => state.phase.kind),
      ['hang', 'place', 'place', 'choose'],
    );
  });

  for (const level of LEVELS) {
    test(`${level} plays a legal move in every phase`, () => {
      for (const [name, state] of Object.entries(positions())) {
        // A short clock for hard: on an empty tree it would otherwise use its full four seconds.
        const move = chooseMove(state, level, mulberry32(1), 300);
        assert.doesNotThrow(() => assertLegal(state, move), name);
      }
    });
  }

  test('hard takes a win this turn', () => {
    const state = winThisTurn();
    const response = handleRequest({ type: 'bestMove', id: 7, state, level: 'hard', seed: 1 });
    assert.equal(response.type, 'move');
    assert.equal(response.id, 7);
    if (response.type !== 'move') return;
    const after = applyMove(state, response.move).state;
    assert.equal(after.phase.kind === 'over' && after.phase.winner, 'frost');
  });

  test('master plays the trained network, and takes a win this turn', () => {
    setNetwork(loadNetwork(readFileSync(new URL('../models/pilot-2026-12-14.ynet', import.meta.url))));
    try {
      for (const [name, state] of Object.entries(positions())) {
        assert.doesNotThrow(() => assertLegal(state, chooseMove(state, 'master', mulberry32(1), 300)), name);
      }
      const state = winThisTurn();
      const after = applyMove(state, chooseMove(state, 'master', mulberry32(1), 300)).state;
      assert.equal(after.phase.kind === 'over' && after.phase.winner, 'frost');
      // Rules the network wasn't trained on: master plays as hard.
      const variant = createGame({ lineLength: 4 });
      assertLegal(variant, chooseMove(variant, 'master', mulberry32(1), 100));
    } finally {
      setNetwork(null);
    }
  });

  test('the coach rates every legal move, and its chances add up', () => {
    setNetwork(loadNetwork(readFileSync(new URL('../models/pilot-2026-12-14.ynet', import.meta.url))));
    try {
      for (const [name, state] of Object.entries(positions())) {
        const c = coachPosition(state, 200);
        assert.equal(c.player, state.turn, name);
        assert.equal(c.moves.length, legalMoves(state).length, name);
        for (const { move } of c.moves) assertLegal(state, move);
        const total = c.moves.reduce((sum, m) => sum + m.share, 0);
        assert.ok(Math.abs(total - 1) < 1e-6, `${name}: shares add up to ${total}`);
        assert.ok(c.moves.every((m, i) => i === 0 || m.share <= c.moves[i - 1].share), `${name}: best first`);
        const { frost, holly, draw } = c.chances;
        assert.ok(Math.abs(frost + holly + draw - 1) < 1e-9 && Math.min(frost, holly, draw) >= 0, name);
        assert.ok(c.turnsLeft > 0 && c.simulations >= 16, name);
      }
      // A win this turn: the coach likes the winning move best and gives Frost the game.
      const state = winThisTurn();
      const c = coachPosition(state, 200);
      const after = applyMove(state, c.moves[0].move).state;
      assert.equal(after.phase.kind === 'over' && after.phase.winner, 'frost');
      assert.ok(c.chances.frost > 0.8, `Frost's chance ${c.chances.frost}`);
    } finally {
      setNetwork(null);
    }
  });

  test('without the network, the coach answers with an error', () => {
    const response = handleRequest({ type: 'coach', id: 9, state: createGame(), timeMs: 100 });
    assert.equal(response.type, 'error');
    assert.equal(response.id, 9);
  });

  test('the same seed picks the same move', () => {
    const state = positions()['a mid-game placement'];
    for (const level of ['easy', 'medium'] as const) {
      const request: EngineRequest = { type: 'bestMove', id: 1, state, level, seed: 12345 };
      assert.deepEqual(handleRequest(request), handleRequest(request));
    }
  });

  test('easy sometimes strays from its best move', () => {
    const state = positions()['a mid-game placement'];
    const moves = new Set<string>();
    for (let seed = 1; seed <= 40; seed++) moves.add(JSON.stringify(chooseMove(state, 'easy', mulberry32(seed))));
    assert.ok(moves.size > 1);
  });

  test('analysis answers with its id and a completed search', () => {
    const response = handleRequest({ type: 'analyse', id: 3, state: positions()['a mid-game placement'], timeMs: 50 });
    assert.equal(response.type, 'analysis');
    assert.equal(response.id, 3);
    if (response.type !== 'analysis') return;
    assert.ok(response.analysis.depth >= 1);
    assert.ok(response.analysis.best);
  });

  test('a finished game: analysis reports the winner, and there is no move to make', () => {
    const over = place(winThisTurn(), 'e1', 'snowman').state;
    const analysis = handleRequest({ type: 'analyse', id: 1, state: over, timeMs: 50 });
    assert.ok(analysis.type === 'analysis' && analysis.analysis.win?.player === 'frost');
    const move = handleRequest({ type: 'bestMove', id: 2, state: over, level: 'medium', seed: 1 });
    assert.equal(move.type, 'error');
    assert.equal(move.id, 2);
  });

  test('a bad request comes back as an error, not an exception', () => {
    const state = createGame();
    const response = handleRequest({ type: 'bestMove', id: 4, state, level: 'expert' as Level, seed: 1 });
    assert.deepEqual(response, { type: 'error', id: 4, message: 'Unknown level "expert"' });
  });
});

/** Stands in for a Web Worker: it answers only when the test says so. */
class FakeWorker {
  static instances: FakeWorker[] = [];
  /** `new Worker` throws, like a browser that refuses blob: workers outright. */
  static refuse = false;
  /** The script never loads, like a browser that refuses blob: workers with an error event. */
  static neverLoad = false;

  onmessage: ((event: { data: WorkerMessage }) => void) | null = null;
  onerror: ((event: { message: string; preventDefault(): void }) => void) | null = null;
  inbox: EngineRequest[] = [];
  terminated = false;

  constructor() {
    if (FakeWorker.refuse) throw new Error('Workers are not allowed here');
    FakeWorker.instances.push(this);
    if (!FakeWorker.neverLoad) queueMicrotask(() => this.onmessage?.({ data: { type: 'ready' } }));
  }

  postMessage(request: EngineRequest): void {
    this.inbox.push(structuredClone(request));
  }

  terminate(): void {
    this.terminated = true;
  }

  /** Answer the oldest request. Delivered even after terminate, like a message already on its way. */
  answer(): void {
    const request = this.inbox.shift();
    assert.ok(request, 'no request to answer');
    this.onmessage?.({ data: handleRequest(request) });
  }

  fail(message: string): void {
    this.onerror?.({ message, preventDefault() {} });
  }
}

/** Resolves on the next macrotask, after pending promise callbacks have run. */
const tick = () => new Promise((resolve) => setTimeout(resolve, 0));

function track<T>(promise: Promise<T>): { settled: () => boolean; promise: Promise<T> } {
  let settled = false;
  promise.then(
    () => (settled = true),
    () => (settled = true),
  );
  return { settled: () => settled, promise };
}

describe('engine client', () => {
  const globals = globalThis as unknown as Record<string, unknown>;
  const saved = { Worker: globals.Worker, source: globals.__WORKER_SOURCE__ };

  beforeEach(() => {
    FakeWorker.instances = [];
    FakeWorker.refuse = false;
    FakeWorker.neverLoad = false;
    globals.Worker = FakeWorker;
    globals.__WORKER_SOURCE__ = '/* worker */';
  });

  afterEach(() => {
    globals.Worker = saved.Worker;
    globals.__WORKER_SOURCE__ = saved.source;
  });

  test('analysis and moves run in separate workers', async () => {
    const engine = createEngine();
    const state = positions()['a mid-game placement'];
    const analysis = engine.analyse(state, { timeMs: 20 });
    const move = engine.bestMove(state, 'medium');
    assert.equal(FakeWorker.instances.length, 2);
    const [analysisWorker, moveWorker] = FakeWorker.instances;
    assert.equal(analysisWorker.inbox[0].type, 'analyse');
    assert.equal(moveWorker.inbox[0].type, 'bestMove');
    moveWorker.answer();
    assertLegal(state, await move);
    analysisWorker.answer();
    assert.ok((await analysis)?.best);
  });

  test('a new analysis supersedes the running one, which resolves to null', async () => {
    const engine = createEngine();
    const state = positions()['a mid-game placement'];
    const first = engine.analyse(state, { timeMs: 20 });
    const second = engine.analyse(createGame(), { timeMs: 20 });
    assert.equal(await first, null);
    const [old, fresh] = FakeWorker.instances;
    assert.ok(old.terminated, 'the busy worker is terminated');
    assert.ok(!fresh.terminated);
    const pending = track(second);
    old.answer(); // a stale answer is ignored
    await tick();
    assert.equal(pending.settled(), false);
    fresh.answer();
    assert.equal((await second)?.best?.type, 'hang');
  });

  test('the coach shares the analysis worker: each supersedes the other', async () => {
    const engine = createEngine();
    const state = positions()['a mid-game placement'];
    const analysis = engine.analyse(state, { timeMs: 20 });
    const coach = engine.coach(state, { timeMs: 20 });
    assert.equal(await analysis, null);
    assert.equal(FakeWorker.instances.length, 2);
    assert.equal(FakeWorker.instances[1].inbox[0].type, 'coach');
    // No network in this test: the coach's error rejects its promise.
    FakeWorker.instances[1].answer();
    await assert.rejects(coach, /trained network/);
  });

  test('an idle worker is reused', async () => {
    const engine = createEngine();
    const first = engine.analyse(createGame(), { timeMs: 20 });
    FakeWorker.instances[0].answer();
    await first;
    const second = engine.analyse(createGame(), { timeMs: 20 });
    assert.equal(FakeWorker.instances.length, 1);
    FakeWorker.instances[0].answer();
    assert.ok(await second);
  });

  test('cancel stops both workers: analysis resolves to null and the move rejects with AbortError', async () => {
    const engine = createEngine();
    const state = positions()['a mid-game placement'];
    const analysis = engine.analyse(state, { timeMs: 20 });
    const move = engine.bestMove(state, 'hard');
    engine.cancel();
    assert.equal(await analysis, null);
    await assert.rejects(move, { name: 'AbortError' });
    assert.ok(FakeWorker.instances.every((w) => w.terminated));

    const again = engine.bestMove(state, 'easy');
    assert.equal(FakeWorker.instances.length, 3, 'a fresh worker starts on the next request');
    FakeWorker.instances[2].answer();
    assertLegal(state, await again);
  });

  test('a new move request supersedes the running one, which rejects with AbortError', async () => {
    const engine = createEngine();
    const state = positions()['a mid-game placement'];
    const first = engine.bestMove(state, 'medium');
    const second = engine.bestMove(state, 'easy');
    await assert.rejects(first, { name: 'AbortError' });
    FakeWorker.instances[1].answer();
    assertLegal(state, await second);
  });

  test('an error from the search rejects the move', async () => {
    const engine = createEngine();
    const over = place(winThisTurn(), 'e1', 'snowman').state;
    const move = engine.bestMove(over, 'easy');
    FakeWorker.instances[0].answer();
    await assert.rejects(move, /game is over/);
  });

  test('a worker that crashes after loading rejects its request, and the next request gets a new worker', async () => {
    const engine = createEngine();
    const state = positions()['a mid-game placement'];
    const move = engine.bestMove(state, 'easy');
    await tick(); // let it load
    FakeWorker.instances[0].fail('out of memory');
    await assert.rejects(move, /out of memory/);
    const again = engine.bestMove(state, 'easy');
    assert.equal(FakeWorker.instances.length, 2);
    FakeWorker.instances[1].answer();
    assertLegal(state, await again);
  });

  test('where new Worker throws, the search runs on the main thread', async () => {
    FakeWorker.refuse = true;
    const engine = createEngine();
    const state = positions()['a mid-game placement'];
    const analysis = await engine.analyse(state, { timeMs: 20 });
    assert.ok(analysis?.best);
    assertLegal(state, await engine.bestMove(state, 'medium'));
    assert.equal(FakeWorker.instances.length, 0);
  });

  test('where the worker fails to load, the search moves to the main thread', async () => {
    FakeWorker.neverLoad = true;
    const engine = createEngine();
    const state = positions()['a mid-game placement'];
    const move = engine.bestMove(state, 'easy');
    FakeWorker.instances[0].fail('blocked');
    assertLegal(state, await move);
    assertLegal(state, await engine.bestMove(state, 'easy'));
    assert.equal(FakeWorker.instances.length, 1, 'no more workers are tried');
  });

  test('on the main thread, a request cancelled before it starts never runs', async () => {
    FakeWorker.refuse = true;
    const engine = createEngine();
    const started = performance.now();
    const analysis = engine.analyse(createGame(), { timeMs: 10_000 });
    engine.cancel();
    assert.equal(await analysis, null);
    await tick(); // the search would have started here
    assert.ok(performance.now() - started < 1000, 'the cancelled search ran anyway');
  });
});
