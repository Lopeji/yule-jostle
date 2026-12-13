/**
 * A compact, fast copy of the rules for searching and self-play.
 *
 * engine.ts is the reference: readable, immutable, with events. This module
 * plays exactly the same game (test/core.test.ts checks them move for move)
 * on typed arrays, with moves as small integers, so a search can visit
 * hundreds of thousands of positions a second.
 *
 * Move codes, with n = size × size squares:
 *   0 … n-1      place a snowball on square s
 *   n … 2n-1     place a snowman
 *   2n … 3n-1    hang a bell
 *   3n … 4n-1    gather the piece on square s
 *   4n + w       build line window w (see `lineWindows`)
 * They double as the action space of a policy network.
 */
import { DIRECTIONS, colOf, geometryFor, lineWindows, onTree, rowOf, toIndex } from './board.ts';
import type { Cell, Config, GameState, Move, Phase, Piece, Player } from './types.ts';

// Piece codes: 0 is empty; 1 + owner * 3 + kind, owner 0 = Frost, 1 = Holly; kind 0 snowball, 1 snowman, 2 bell.
const SNOWBALL = 0;
const SNOWMAN = 1;
const BELL = 2;
const code = (owner: number, kind: number) => 1 + owner * 3 + kind;
const ownerOf = (piece: number) => (piece - 1) / 3 | 0;
const kindOf = (piece: number) => (piece - 1) % 3;

export const HANG = 0;
export const PLACE = 1;
export const CHOOSE = 2;
export const OVER = 3;

const REASONS = ['parade', 'family', 'jingle', 'turnLimit', 'snowedIn'] as const;
const PARADE = 0;
const FAMILY = 1;
const JINGLE = 2;
const TURN_LIMIT = 3;
const SNOWED_IN = 4;

/** Everything about a ruleset that never changes during a game, precomputed. */
export interface Core {
  readonly config: Readonly<Config>;
  readonly size: number;
  /** Squares on the grid (size × size). */
  readonly n: number;
  readonly squares: Int16Array;
  readonly levels: Int8Array;
  readonly maxLevel: number;
  /** For square s and direction d (0–7): the neighbour, or -1 off the tree. */
  readonly neighbour: Int16Array;
  /** For square s and direction d: the square two steps away, or -1 off the tree. */
  readonly beyond: Int16Array;
  readonly lineLength: number;
  /** Line windows, `lineLength` squares each, flattened. */
  readonly windows: Int16Array;
  readonly windowCount: number;
  /** Squares a bell may hang on, nearest level first: [level, squares][] from bellLevel down. */
  readonly hangLevels: readonly Int16Array[];
  /** Number of distinct move codes. */
  readonly moveCount: number;
}

/**
 * A position. `cells` holds the board followed by eight counters:
 * snowballs and snowmen in Frost's supply, the same for Holly, bells in hand
 * (Frost, Holly) and bells captured (Frost, Holly).
 */
export interface Pos {
  readonly cells: Int8Array;
  turn: number;
  turnNumber: number;
  phase: number;
  /** When over: the winner (0 Frost, 1 Holly) or -1 for a draw. */
  winner: number;
  /** When over: index into REASONS. */
  reason: number;
  /** Hang: the squares. Choose: the move codes (builds, then gathers). Otherwise empty. */
  options: number[];
}

// Counter offsets after the board.
const SUPPLY = 0; // + owner * 2 + kind
const IN_HAND = 4; // + owner
const CAPTURED = 6; // + owner

const cores = new Map<string, Core>();

export function coreFor(config: Readonly<Config>): Core {
  const key = JSON.stringify(config);
  let core = cores.get(key);
  if (core) return core;
  const geometry = geometryFor(config);
  const { size } = geometry;
  const n = size * size;
  const neighbour = new Int16Array(n * 8).fill(-1);
  const beyond = new Int16Array(n * 8).fill(-1);
  for (const s of geometry.squares) {
    const row = rowOf(s, size);
    const col = colOf(s, size);
    DIRECTIONS.forEach(([dr, dc], d) => {
      if (onTree(geometry, row + dr, col + dc)) neighbour[s * 8 + d] = toIndex(row + dr, col + dc, size);
      if (onTree(geometry, row + 2 * dr, col + 2 * dc)) beyond[s * 8 + d] = toIndex(row + 2 * dr, col + 2 * dc, size);
    });
  }
  const runs = lineWindows(geometry, config.lineLength);
  const hangLevels: Int16Array[] = [];
  for (let level = config.bellLevel; level <= geometry.maxLevel; level++) {
    hangLevels.push(Int16Array.from(geometry.squares.filter((s) => geometry.levels[s] === level)));
  }
  core = {
    config,
    size,
    n,
    squares: Int16Array.from(geometry.squares),
    levels: Int8Array.from(geometry.levels),
    maxLevel: geometry.maxLevel,
    neighbour,
    beyond,
    lineLength: config.lineLength,
    windows: Int16Array.from(runs.flat()),
    windowCount: runs.length,
    hangLevels,
    moveCount: 4 * n + runs.length,
  };
  cores.set(key, core);
  return core;
}

// ---------------------------------------------------------------------------
// Conversion to and from the reference engine's types.

const PLAYERS: readonly Player[] = ['frost', 'holly'];
const KINDS = ['snowball', 'snowman', 'bell'] as const;
const PIECES: readonly Piece[] = [0, 1].flatMap((owner) =>
  KINDS.map((kind) => Object.freeze({ owner: PLAYERS[owner], kind })),
);

export function fromState(core: Core, state: GameState): Pos {
  const { n } = core;
  const cells = new Int8Array(n + 8);
  state.board.forEach((cell, i) => {
    if (cell) cells[i] = code(cell.owner === 'frost' ? 0 : 1, KINDS.indexOf(cell.kind));
  });
  PLAYERS.forEach((player, owner) => {
    const p = state.players[player];
    cells[n + SUPPLY + owner * 2 + SNOWBALL] = p.supply.snowball;
    cells[n + SUPPLY + owner * 2 + SNOWMAN] = p.supply.snowman;
    cells[n + IN_HAND + owner] = p.bells;
    cells[n + CAPTURED + owner] = p.captured;
  });
  const { phase } = state;
  const pos: Pos = {
    cells,
    turn: state.turn === 'frost' ? 0 : 1,
    turnNumber: state.turnNumber,
    phase: PLACE,
    winner: -1,
    reason: -1,
    options: [],
  };
  switch (phase.kind) {
    case 'hang':
      pos.phase = HANG;
      pos.options = [...phase.options];
      break;
    case 'place':
      break;
    case 'choose':
      pos.phase = CHOOSE;
      pos.options = [...phase.rows.map((line) => 4 * n + windowIndex(core, line)), ...phase.pieces.map((at) => 3 * n + at)];
      break;
    case 'over':
      pos.phase = OVER;
      pos.winner = phase.winner === null ? -1 : phase.winner === 'frost' ? 0 : 1;
      pos.reason = REASONS.indexOf(phase.reason);
      break;
  }
  return pos;
}

export function toState(core: Core, pos: Pos): GameState {
  const { n, lineLength } = core;
  const { cells } = pos;
  const board: Cell[] = Array.from({ length: n }, (_, i) => (cells[i] ? PIECES[cells[i] - 1] : null));
  const player = (owner: number) => ({
    supply: { snowball: cells[n + SUPPLY + owner * 2], snowman: cells[n + SUPPLY + owner * 2 + 1] },
    bells: cells[n + IN_HAND + owner],
    captured: cells[n + CAPTURED + owner],
  });
  let phase: Phase;
  switch (pos.phase) {
    case HANG:
      phase = { kind: 'hang', options: [...pos.options] };
      break;
    case PLACE:
      phase = { kind: 'place' };
      break;
    case CHOOSE: {
      const rows = pos.options
        .filter((m) => m >= 4 * n)
        .map((m) => Array.from(core.windows.subarray((m - 4 * n) * lineLength, (m - 4 * n + 1) * lineLength)));
      phase = { kind: 'choose', rows, pieces: pos.options.filter((m) => m < 4 * n).map((m) => m - 3 * n) };
      break;
    }
    default: {
      const reason = REASONS[pos.reason];
      phase =
        pos.winner < 0
          ? { kind: 'over', winner: null, reason: reason as 'turnLimit' | 'snowedIn' }
          : { kind: 'over', winner: PLAYERS[pos.winner], reason: reason as 'parade' | 'family' | 'jingle' };
    }
  }
  return {
    config: core.config,
    board,
    players: { frost: player(0), holly: player(1) },
    turn: PLAYERS[pos.turn],
    turnNumber: pos.turnNumber,
    phase,
  };
}

function windowIndex(core: Core, line: readonly number[]): number {
  const sorted = [...line].sort((a, b) => a - b);
  const L = core.lineLength;
  for (let w = 0; w < core.windowCount; w++) {
    let same = true;
    for (let k = 0; k < L && same; k++) same = core.windows[w * L + k] === sorted[k];
    if (same) return w;
  }
  throw new RangeError(`[${line.join(', ')}] is not a line on this tree`);
}

export function encodeMove(core: Core, move: Move): number {
  const { n } = core;
  switch (move.type) {
    case 'place':
      return (move.kind === 'snowman' ? n : 0) + move.at;
    case 'hang':
      return 2 * n + move.at;
    case 'gather':
      return 3 * n + move.at;
    case 'build':
      return 4 * n + windowIndex(core, move.line);
  }
}

export function decodeMove(core: Core, m: number): Move {
  const { n, lineLength } = core;
  if (m < n) return { type: 'place', kind: 'snowball', at: m };
  if (m < 2 * n) return { type: 'place', kind: 'snowman', at: m - n };
  if (m < 3 * n) return { type: 'hang', at: m - 2 * n };
  if (m < 4 * n) return { type: 'gather', at: m - 3 * n };
  const w = m - 4 * n;
  return { type: 'build', line: Array.from(core.windows.subarray(w * lineLength, (w + 1) * lineLength)) };
}

// ---------------------------------------------------------------------------
// Rules. Each mirrors the function of the same name in engine.ts.

export function legalCodes(core: Core, pos: Pos): number[] {
  const { n } = core;
  switch (pos.phase) {
    case HANG:
      return pos.options.map((s) => 2 * n + s);
    case CHOOSE:
      return pos.options.slice();
    case PLACE: {
      const base = n + SUPPLY + pos.turn * 2;
      const balls = pos.cells[base] > 0;
      const men = pos.cells[base + 1] > 0;
      const moves: number[] = [];
      for (const s of core.squares) {
        if (pos.cells[s] !== 0) continue;
        if (balls) moves.push(s);
        if (men) moves.push(n + s);
      }
      return moves;
    }
    default:
      return [];
  }
}

function copy(pos: Pos): Pos {
  return { ...pos, cells: pos.cells.slice(), options: [] };
}

/** The position after move `m`, which must be legal. The input is not modified. */
export function play(core: Core, pos: Pos, m: number): Pos {
  const { n } = core;
  const next = copy(pos);
  const { cells } = next;
  const me = pos.turn;
  if (m < 2 * n) {
    const kind = m < n ? SNOWBALL : SNOWMAN;
    const at = m < n ? m : m - n;
    cells[n + SUPPLY + me * 2 + kind]--;
    cells[at] = code(me, kind);
    jostle(core, next, at, kind);
    endOfPlacement(core, next);
  } else if (m < 3 * n) {
    cells[m - 2 * n] = code(me, BELL);
    cells[n + IN_HAND + me]--;
    next.phase = PLACE;
  } else if (m < 4 * n) {
    cells[m - 3 * n] = 0;
    cells[n + SUPPLY + me * 2 + SNOWMAN]++;
    endTurn(core, next);
  } else {
    build(core, next, m - 4 * n);
  }
  return next;
}

function jostle(core: Core, pos: Pos, at: number, pusherKind: number): void {
  const { n, neighbour, beyond, levels } = core;
  const { cells } = pos;
  const mover = pos.turn;
  for (let d = 0; d < 8; d++) {
    const from = neighbour[at * 8 + d];
    if (from < 0) continue;
    const target = cells[from];
    if (target === 0) continue;
    const kind = kindOf(target);
    if (pusherKind === SNOWBALL && kind === SNOWMAN) continue;
    const owner = ownerOf(target);
    const to = beyond[at * 8 + d];
    if (to < 0) {
      cells[from] = 0;
      if (kind === BELL) {
        if (owner !== mover) cells[n + CAPTURED + mover]++;
        else cells[n + IN_HAND + owner]++;
      } else {
        cells[n + SUPPLY + owner * 2 + kind]++;
      }
      continue;
    }
    if (kind === BELL && levels[to] < levels[from]) continue;
    const occupant = cells[to];
    if (occupant === 0) {
      cells[to] = target;
      cells[from] = 0;
    } else if (kind === SNOWMAN && kindOf(occupant) === BELL) {
      cells[from] = 0;
      cells[to] = 0;
      cells[n + SUPPLY + owner * 2 + SNOWMAN]++;
      const bellOwner = ownerOf(occupant);
      if (bellOwner !== owner) cells[n + CAPTURED + owner]++;
      else cells[n + IN_HAND + bellOwner]++;
    }
  }
}

function endOfPlacement(core: Core, pos: Pos): void {
  const { n, config, windows, windowCount, lineLength: L } = core;
  const { cells } = pos;
  const me = pos.turn;
  const opp = 1 - me;
  const bells = config.bells > 0;

  if (bells && cells[n + CAPTURED + me] >= config.bells) return win(pos, me, JINGLE);
  const ball = code(me, SNOWBALL);
  const man = code(me, SNOWMAN);
  const rows: number[] = [];
  let parade = false;
  for (let w = 0; w < windowCount && !parade; w++) {
    let mine = true;
    let hasBall = false;
    for (let k = 0; k < L; k++) {
      const c = cells[windows[w * L + k]];
      if (c === ball) hasBall = true;
      else if (c !== man) {
        mine = false;
        break;
      }
    }
    if (!mine) continue;
    if (!hasBall) parade = true;
    else rows.push(4 * n + w);
  }
  if (parade) return win(pos, me, PARADE);
  let men = 0;
  for (const s of core.squares) if (cells[s] === man) men++;
  if (men >= config.pieces) return win(pos, me, FAMILY);
  if (bells && cells[n + CAPTURED + opp] >= config.bells) return win(pos, opp, JINGLE);

  const pieces: number[] = [];
  if (cells[n + SUPPLY + me * 2] + cells[n + SUPPLY + me * 2 + 1] === 0) {
    for (let s = 0; s < n; s++) if (cells[s] === ball || cells[s] === man) pieces.push(3 * n + s);
  }
  if (rows.length + pieces.length === 0) return endTurn(core, pos);
  if (rows.length === 1 && pieces.length === 0) return build(core, pos, rows[0] - 4 * n);
  if (rows.length === 0 && pieces.length === 1) {
    cells[pieces[0] - 3 * n] = 0;
    cells[n + SUPPLY + me * 2 + SNOWMAN]++;
    return endTurn(core, pos);
  }
  pos.phase = CHOOSE;
  pos.options = [...rows, ...pieces];
}

function build(core: Core, pos: Pos, w: number): void {
  const { n, windows, lineLength: L } = core;
  for (let k = 0; k < L; k++) pos.cells[windows[w * L + k]] = 0;
  pos.cells[n + SUPPLY + pos.turn * 2 + SNOWMAN] += L;
  endTurn(core, pos);
}

function endTurn(core: Core, pos: Pos): void {
  pos.turnNumber++;
  pos.turn = 1 - pos.turn;
  pos.options = [];
  const { turnLimit } = core.config;
  if (turnLimit > 0 && pos.turnNumber >= turnLimit) return draw(pos, TURN_LIMIT);
  beginTurn(core, pos);
  if (pos.phase === PLACE && !canPlace(core, pos)) draw(pos, SNOWED_IN);
}

function beginTurn(core: Core, pos: Pos): void {
  const { n, config } = core;
  const { cells } = pos;
  const me = pos.turn;
  pos.phase = PLACE;
  if (config.bells <= 0 || cells[n + IN_HAND + me] <= 0) return;
  const bell = code(me, BELL);
  for (const s of core.squares) if (cells[s] === bell) return;
  for (const level of core.hangLevels) {
    const options: number[] = [];
    for (const s of level) if (cells[s] === 0) options.push(s);
    if (options.length > 0) {
      pos.phase = HANG;
      pos.options = options;
      return;
    }
  }
}

function canPlace(core: Core, pos: Pos): boolean {
  const { n } = core;
  if (pos.cells[n + SUPPLY + pos.turn * 2] + pos.cells[n + SUPPLY + pos.turn * 2 + 1] === 0) return false;
  for (const s of core.squares) if (pos.cells[s] === 0) return true;
  return false;
}

function win(pos: Pos, winner: number, reason: number): void {
  pos.turnNumber++;
  pos.phase = OVER;
  pos.winner = winner;
  pos.reason = reason;
  pos.options = [];
}

function draw(pos: Pos, reason: number): void {
  pos.phase = OVER;
  pos.winner = -1;
  pos.reason = reason;
  pos.options = [];
}

// ---------------------------------------------------------------------------
// Evaluation: a weighted sum of features, each counted for me minus the opponent.

/** What each feature of a position is worth. Scores are in hundredths of a bell-ish unit. */
export interface EvalWeights {
  /** Each opposing bell captured. */
  readonly captured: number;
  /** Each snowman waiting in the supply. */
  readonly supplySnowman: number;
  /** A line of the player's snowmen (a parade the opponent hasn't broken up yet). */
  readonly parade: number;
  /** Per snowball in a full line of the player's pieces (a build waiting for the turn to end). */
  readonly build: number;
  /** A line with two snowmen and an empty square. */
  readonly nearParade: number;
  /** A line with two snowballs and an empty square. */
  readonly nearBuild: number;
  /** Per snowball in any other line with no opposing piece or bell. */
  readonly openBall: number;
  /** Per snowman in any other line with no opposing piece or bell. */
  readonly openMan: number;
  /** Each snowman on the tree. */
  readonly snowman: number;
  /** Each snowball on the tree. */
  readonly snowball: number;
  /** Per level above the foot, for each snowball or snowman. */
  readonly height: number;
  /** Per level a bell has slipped below its hanging level. */
  readonly bellDrop: number;
}

export const FEATURES: readonly (keyof EvalWeights)[] = [
  'captured', 'supplySnowman', 'parade', 'build', 'nearParade', 'nearBuild',
  'openBall', 'openMan', 'snowman', 'snowball', 'height', 'bellDrop',
];

/** The original hand-picked weights. */
export const HAND_WEIGHTS: EvalWeights = {
  captured: 150, supplySnowman: 40, parade: 500, build: 40, nearParade: 45, nearBuild: 12,
  openBall: 1, openMan: 2, snowman: 40, snowball: 1, height: 0.5, bellDrop: -10,
};

/**
 * Weights fitted to 2,000 self-play games at depth 2 (`npm run tune`). Against
 * the hand-picked ones at depth 3 they won 63, drew 2 and lost 35 of 100 games.
 */
export const TUNED_WEIGHTS: EvalWeights = {
  captured: 90.4, supplySnowman: 82.2, parade: 500, build: 10.1, nearParade: 12.9, nearBuild: 20.6,
  openBall: 2.8, openMan: 2.9, snowman: 93.7, snowball: 1.4, height: 1.2, bellDrop: -3.1,
};

/** The weights the engine plays with. */
export const DEFAULT_WEIGHTS: EvalWeights = TUNED_WEIGHTS;

/**
 * Count each feature for `me` minus the opponent (0 Frost, 1 Holly). The
 * evaluation is the dot product of these with the weights, in FEATURES order.
 */
export function evalFeatures(core: Core, pos: Pos, me: number, out = new Float64Array(FEATURES.length)): Float64Array {
  out.fill(0);
  const { n, config, windows, windowCount, lineLength: L, levels, maxLevel, squares } = core;
  const { cells } = pos;
  const opp = 1 - me;
  if (config.bells > 0) out[0] = cells[n + CAPTURED + me] - cells[n + CAPTURED + opp];
  out[1] = cells[n + SUPPLY + me * 2 + SNOWMAN] - cells[n + SUPPLY + opp * 2 + SNOWMAN];

  for (let w = 0; w < windowCount; w++) {
    let myBalls = 0;
    let myMen = 0;
    let oppBalls = 0;
    let oppMen = 0;
    let blocked = false;
    for (let k = 0; k < L; k++) {
      const c = cells[windows[w * L + k]];
      if (c === 0) continue;
      const kind = kindOf(c);
      if (kind === BELL) {
        blocked = true;
        break;
      }
      if (ownerOf(c) === me) {
        if (kind === SNOWBALL) myBalls++;
        else myMen++;
      } else if (kind === SNOWBALL) oppBalls++;
      else oppMen++;
    }
    if (blocked) continue;
    if (oppBalls + oppMen === 0) lineFeatures(out, myBalls, myMen, L, 1);
    if (myBalls + myMen === 0) lineFeatures(out, oppBalls, oppMen, L, -1);
  }

  for (const s of squares) {
    const c = cells[s];
    if (c === 0) continue;
    const kind = kindOf(c);
    const sign = ownerOf(c) === me ? 1 : -1;
    if (kind === BELL) out[11] += sign * (levels[s] - config.bellLevel);
    else {
      out[kind === SNOWMAN ? 8 : 9] += sign;
      out[10] += sign * (maxLevel - levels[s]);
    }
  }
  return out;
}

function lineFeatures(out: Float64Array, balls: number, men: number, length: number, sign: number): void {
  if (men === length) out[2] += sign;
  else if (balls + men === length) out[3] += sign * balls;
  else if (men === length - 1 && balls === 0) out[4] += sign;
  else if (balls === length - 1 && men === 0) out[5] += sign;
  else {
    out[6] += sign * balls;
    out[7] += sign * men;
  }
}

const scratch = new Float64Array(FEATURES.length);

/** Heuristic score from `me`'s side (0 Frost, 1 Holly). Higher is better. */
export function evaluatePos(core: Core, pos: Pos, me: number, weights: EvalWeights = DEFAULT_WEIGHTS): number {
  const WIN = 1_000_000;
  if (pos.phase === OVER) return pos.winner < 0 ? 0 : pos.winner === me ? WIN : -WIN;
  const f = evalFeatures(core, pos, me, scratch);
  let score = 0;
  for (let i = 0; i < FEATURES.length; i++) score += weights[FEATURES[i]] * f[i];
  return score;
}
