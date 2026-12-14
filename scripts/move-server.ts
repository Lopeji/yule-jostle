/**
 * Answer move requests from the Python trainer, one JSON line in and one out,
 * so a network can play the alpha-beta engine:
 *
 *   {"spec": "minimax:2", "seed": 7, "turnLimit": 200, "pos": {"cells": [...], "turn": 0, ...}}
 *   → {"move": 123}
 *
 * `pos` is the fast core's position (src/core.ts), as train/yule/game.py writes it.
 * `spec` is any player name the CLI accepts. Errors come back as {"error": "..."}.
 */
import { createInterface } from 'node:readline';
import { agentFromSpec, coreFor, createGame, encodeMove, mulberry32, toState } from '../src/index.ts';
import type { Agent, Core, Pos } from '../src/index.ts';

const cores = new Map<number, Core>();
const agents = new Map<string, Agent>();

function coreWith(turnLimit: number): Core {
  let core = cores.get(turnLimit);
  if (!core) {
    core = coreFor(createGame({ turnLimit }).config);
    cores.set(turnLimit, core);
  }
  return core;
}

const rl = createInterface({ input: process.stdin });
rl.on('line', (line) => {
  if (!line.trim()) return;
  try {
    const req = JSON.parse(line);
    const core = coreWith(req.turnLimit ?? 200);
    const p = req.pos;
    const pos: Pos = {
      cells: Int8Array.from(p.cells),
      turn: p.turn,
      turnNumber: p.turnNumber,
      phase: p.phase,
      winner: p.winner,
      reason: p.reason,
      options: [...p.options],
    };
    const key = `${req.spec}|${req.seed ?? 1}`;
    let agent = agents.get(key);
    if (!agent) {
      agent = agentFromSpec(req.spec, mulberry32(req.seed ?? 1));
      agents.set(key, agent);
    }
    process.stdout.write(JSON.stringify({ move: encodeMove(core, agent(toState(core, pos))) }) + '\n');
  } catch (error) {
    process.stdout.write(JSON.stringify({ error: String(error) }) + '\n');
  }
});
