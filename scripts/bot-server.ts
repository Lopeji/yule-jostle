/**
 * Let the Python trainer (train/) play against the TypeScript computer players.
 *
 *   node scripts/bot-server.ts
 *
 * Reads one JSON request per line on stdin and answers one line on stdout:
 *
 *   {"spec": "minimax:2", "seed": 7, "turnLimit": 200, "pos": {cells, turn, turnNumber, phase, winner, reason, options}}
 *   -> {"move": 61}
 *
 * `pos` is a fast-core position as train/yule/game.py writes it (Pos.to_json).
 * Each request builds a fresh player from its spec and seed, so answers don't
 * depend on earlier requests.
 */
import { createInterface } from 'node:readline';
import { agentFromSpec, coreFor, createGame, encodeMove, mulberry32, toState } from '../src/index.ts';
import type { Core, Pos } from '../src/index.ts';

const cores = new Map<number, Core>();
const coreWithLimit = (turnLimit: number) => {
  let core = cores.get(turnLimit);
  if (!core) cores.set(turnLimit, (core = coreFor(createGame({ turnLimit }).config)));
  return core;
};

const lines = createInterface({ input: process.stdin });
lines.on('line', (line) => {
  if (!line.trim()) return;
  try {
    const req = JSON.parse(line);
    const core = coreWithLimit(req.turnLimit ?? 0);
    const p = req.pos;
    const pos: Pos = {
      cells: Int8Array.from(p.cells),
      turn: p.turn,
      turnNumber: p.turnNumber,
      phase: p.phase,
      winner: p.winner,
      reason: p.reason,
      options: p.options,
    };
    const agent = agentFromSpec(req.spec, mulberry32(req.seed ?? 1));
    process.stdout.write(JSON.stringify({ move: encodeMove(core, agent(toState(core, pos))) }) + '\n');
  } catch (e) {
    process.stdout.write(JSON.stringify({ error: String(e) }) + '\n');
  }
});
