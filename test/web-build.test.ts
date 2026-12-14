import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import vm from 'node:vm';
import { buildPage, buildWorker } from '../scripts/web.ts';
import { applyMove, createGame, legalMoves } from '../src/index.ts';
import { loadNetwork, networkMove, networkView } from '../src/net.ts';

test('the browser game builds into one self-contained page', async () => {
  const page = await buildPage();
  assert.match(page, /^<!DOCTYPE html>/i);
  assert.match(page, /<title>Yule Jostle<\/title>/);
  assert.match(page, /<meta name="claude:search" content="[^"]{40,600}">/);
  // Everything is inlined: no local scripts or stylesheets left to load.
  assert.doesNotMatch(page, /<script[^>]*\ssrc=/i);
  for (const [link] of page.matchAll(/<link[^>]*rel="stylesheet"[^>]*>/gi)) {
    assert.match(link, /href="https:\/\/fonts\.googleapis\.com\//, `unexpected stylesheet ${link}`);
  }
  // The trained network is embedded in the worker: about 1.3 MB of base64.
  assert.ok(page.length > 1_200_000, 'the network is missing from the page');
  assert.ok(page.length < 2_500_000, 'page is unexpectedly large');
});

test('the built worker loads its network, and master plays it', async () => {
  const source = await buildWorker();
  const messages: unknown[] = [];
  // A clock that jumps a second at every reading: the first evaluation then
  // seems to take a second, so master cuts its search to its minimum, 16
  // simulations, and the move doesn't depend on how fast this machine is.
  let clock = 0;
  const scope: Record<string, unknown> = {
    postMessage: (message: unknown) => messages.push(JSON.parse(JSON.stringify(message))),
    performance: { now: () => (clock += 1000) },
    atob,
    TextDecoder,
    console,
  };
  scope.self = scope;
  const context = vm.createContext(scope);
  vm.runInContext(source, context, { timeout: 20_000 });
  assert.deepEqual(messages, [{ type: 'ready' }]);

  // A game Holly starts, a few turns in.
  let state = createGame({}, 'holly');
  for (let i = 0; i < 6; i++) state = applyMove(state, legalMoves(state)[(i * 7) % legalMoves(state).length]).state;
  const request = { type: 'bestMove', id: 1, state, level: 'master', seed: 1 };
  vm.runInContext(`self.onmessage({ data: JSON.parse(${JSON.stringify(JSON.stringify(request))}) })`, context, { timeout: 20_000 });
  const net = loadNetwork(readFileSync(new URL('../models/pilot-2026-12-14.ynet', import.meta.url)));
  assert.deepEqual(messages[1], { type: 'move', id: 1, move: networkMove(net, state, 16) });

  // The coach, the same way: the network's view after 16 simulations.
  const coach = { type: 'coach', id: 2, state, timeMs: 1500 };
  vm.runInContext(`self.onmessage({ data: JSON.parse(${JSON.stringify(JSON.stringify(coach))}) })`, context, { timeout: 20_000 });
  const expected = JSON.parse(JSON.stringify(networkView(net, state, 16)));
  assert.deepEqual(messages[2], { type: 'coaching', id: 2, coaching: expected });
});
