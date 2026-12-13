import {
  DIRECTIONS,
  colOf,
  findRows,
  inBounds,
  isPiece,
  parseSquare,
  rowOf,
  squareName,
  toIndex,
} from './board.ts';
import { makeConfig } from './config.ts';
import type {
  Cell,
  Config,
  DrawReason,
  GameEvent,
  GameState,
  Move,
  MoveResult,
  Phase,
  Piece,
  Player,
  Supply,
  WinReason,
} from './types.ts';

export const PLAYERS: readonly Player[] = ['frost', 'holly'];

export class IllegalMoveError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'IllegalMoveError';
  }
}

export function opponent(player: Player): Player {
  return player === 'frost' ? 'holly' : 'frost';
}

export function createGame(overrides: Partial<Config> = {}, firstPlayer: Player = 'frost'): GameState {
  const config = makeConfig(overrides);
  const board = new Array<Cell>(config.size * config.size).fill(null);
  for (const tree of config.trees) board[parseSquare(tree, config.size)] = 'tree';
  return {
    config,
    board,
    supply: {
      frost: { snowball: config.snowballs, snowman: 0 },
      holly: { snowball: config.snowballs, snowman: 0 },
    },
    built: { frost: 0, holly: 0 },
    turn: firstPlayer,
    turnNumber: 0,
    phase: { kind: 'place' },
  };
}

export function isGameOver(state: GameState): boolean {
  return state.phase.kind === 'over';
}

/** The winner, or null while the game is running or if it was drawn. */
export function winnerOf(state: GameState): Player | null {
  return state.phase.kind === 'over' ? state.phase.winner : null;
}

/** Squares holding `player`'s pieces, in ascending order. */
export function piecesOf(board: readonly Cell[], player: Player): number[] {
  const squares: number[] = [];
  board.forEach((cell, i) => {
    if (isPiece(cell) && cell.owner === player) squares.push(i);
  });
  return squares;
}

export function legalMoves(state: GameState): Move[] {
  const { phase } = state;
  switch (phase.kind) {
    case 'over':
      return [];
    case 'build':
      return phase.options.map((line) => ({ type: 'build', line: [...line] }));
    case 'gather':
      return phase.options.map((at) => ({ type: 'gather', at }));
    case 'place': {
      const supply = state.supply[state.turn];
      const moves: Move[] = [];
      state.board.forEach((cell, at) => {
        if (cell !== null) return;
        if (supply.snowball > 0) moves.push({ type: 'place', kind: 'snowball', at });
        if (supply.snowman > 0) moves.push({ type: 'place', kind: 'snowman', at });
      });
      return moves;
    }
  }
}

/** Apply one move and return the new state plus what happened. The input state is not modified. */
export function applyMove(state: GameState, move: Move): MoveResult {
  if (state.phase.kind === 'over') throw new IllegalMoveError('The game is over');
  const draft = draftOf(state);
  const events: GameEvent[] = [];
  switch (move.type) {
    case 'place':
      place(draft, move, events);
      break;
    case 'build':
      chooseBuild(draft, move, events);
      break;
    case 'gather':
      chooseGather(draft, move, events);
      break;
    default:
      throw new IllegalMoveError(`Unknown move type "${(move as { type?: unknown }).type}"`);
  }
  return { state: draft, events };
}

// ---------------------------------------------------------------------------
// Internals. A Draft is a private, mutable copy of a GameState that applyMove
// works on. Piece objects are shared between states and never mutated.

interface Draft {
  config: Readonly<Config>;
  board: Cell[];
  supply: Record<Player, Supply>;
  built: Record<Player, number>;
  turn: Player;
  turnNumber: number;
  phase: Phase;
}

function draftOf(state: GameState): Draft {
  return {
    config: state.config,
    board: state.board.slice(),
    supply: { frost: { ...state.supply.frost }, holly: { ...state.supply.holly } },
    built: { ...state.built },
    turn: state.turn,
    turnNumber: state.turnNumber,
    phase: state.phase,
  };
}

function wrongPhase(d: Draft, attempted: Move['type']): IllegalMoveError {
  const wanted = d.phase.kind === 'over' ? 'no move (the game is over)' : `a "${d.phase.kind}" move`;
  return new IllegalMoveError(`${d.turn} must make ${wanted}, not a "${attempted}" move`);
}

function checkSquare(d: Draft, at: number): void {
  if (!Number.isInteger(at) || at < 0 || at >= d.board.length) {
    throw new IllegalMoveError(`Square ${at} is not on the board`);
  }
}

function place(d: Draft, move: Extract<Move, { type: 'place' }>, events: GameEvent[]): void {
  if (d.phase.kind !== 'place') throw wrongPhase(d, 'place');
  const { at, kind } = move;
  checkSquare(d, at);
  const name = squareName(at, d.config.size);
  if (kind !== 'snowball' && kind !== 'snowman') throw new IllegalMoveError(`Unknown piece "${kind}"`);
  if (d.board[at] === 'tree') throw new IllegalMoveError(`${name} is a tree`);
  if (d.board[at] !== null) throw new IllegalMoveError(`${name} is not empty`);
  const supply = d.supply[d.turn];
  if (supply[kind] <= 0) throw new IllegalMoveError(`${d.turn} has no ${kind} to place`);

  supply[kind]--;
  const piece: Piece = Object.freeze({ owner: d.turn, kind });
  d.board[at] = piece;
  events.push({ type: 'placed', player: d.turn, kind, at });
  jostle(d, at, piece, events);
  endOfPlacement(d, events);
}

/** Push every neighbour of `at` one square directly away from it. Pushes never chain. */
function jostle(d: Draft, at: number, pusher: Piece, events: GameEvent[]): void {
  const { size } = d.config;
  const row = rowOf(at, size);
  const col = colOf(at, size);
  // Each neighbour moves to a different square two steps out, so the order of pushes doesn't matter.
  for (const [dr, dc] of DIRECTIONS) {
    if (!inBounds(row + dr, col + dc, size)) continue;
    const from = toIndex(row + dr, col + dc, size);
    const target = d.board[from];
    if (!isPiece(target)) continue;
    if (pusher.kind === 'snowball' && target.kind === 'snowman') continue;

    if (!inBounds(row + 2 * dr, col + 2 * dc, size)) {
      d.board[from] = null;
      d.supply[target.owner][target.kind]++;
      events.push({ type: 'fellOff', piece: target, from });
      continue;
    }
    const to = toIndex(row + 2 * dr, col + 2 * dc, size);
    if (d.board[to] !== null) continue; // blocked by a piece or a tree
    d.board[to] = target;
    d.board[from] = null;
    events.push({ type: 'pushed', piece: target, from, to });
  }
}

function endOfPlacement(d: Draft, events: GameEvent[]): void {
  const { size, lineLength } = d.config;
  const me = d.turn;
  if (findRows(d.board, size, lineLength, me, 'snowman').length > 0) {
    win(d, events, me, 'parade');
    return;
  }
  const options = findRows(d.board, size, lineLength, me, 'snowball');
  if (options.length === 1) {
    build(d, options[0], events);
  } else if (options.length > 1) {
    d.phase = { kind: 'build', options };
  } else {
    gatherOrEndTurn(d, events);
  }
}

function chooseBuild(d: Draft, move: Extract<Move, { type: 'build' }>, events: GameEvent[]): void {
  const phase = d.phase;
  if (phase.kind !== 'build') throw wrongPhase(d, 'build');
  const wanted = [...move.line].sort((a, b) => a - b).join(',');
  const line = phase.options.find((option) => option.join(',') === wanted);
  if (!line) throw new IllegalMoveError(`That is not a row ${d.turn} can build`);
  build(d, line, events);
}

function build(d: Draft, line: readonly number[], events: GameEvent[]): void {
  const me = d.turn;
  for (const i of line) d.board[i] = null;
  d.supply[me].snowman++;
  d.built[me]++;
  events.push({ type: 'built', player: me, line: [...line], total: d.built[me] });
  const target = d.config.snowmenToWin;
  if (target > 0 && d.built[me] >= target) {
    win(d, events, me, 'family');
    return;
  }
  gatherOrEndTurn(d, events);
}

function gatherOrEndTurn(d: Draft, events: GameEvent[]): void {
  const supply = d.supply[d.turn];
  if (supply.snowball + supply.snowman > 0) {
    endTurn(d, events);
    return;
  }
  const options = piecesOf(d.board, d.turn);
  if (options.length === 1) {
    gather(d, options[0], events);
  } else if (options.length > 1) {
    d.phase = { kind: 'gather', options };
  } else {
    endTurn(d, events); // no pieces anywhere; can't happen with a valid config
  }
}

function chooseGather(d: Draft, move: Extract<Move, { type: 'gather' }>, events: GameEvent[]): void {
  const phase = d.phase;
  if (phase.kind !== 'gather') throw wrongPhase(d, 'gather');
  if (!phase.options.includes(move.at)) {
    throw new IllegalMoveError(`${d.turn} can't gather from square ${move.at}`);
  }
  gather(d, move.at, events);
}

function gather(d: Draft, at: number, events: GameEvent[]): void {
  const piece = d.board[at];
  if (!isPiece(piece)) throw new Error(`Engine bug: nothing to gather at ${at}`);
  d.board[at] = null;
  d.supply[piece.owner][piece.kind]++;
  events.push({ type: 'gathered', player: d.turn, kind: piece.kind, from: at });
  endTurn(d, events);
}

function endTurn(d: Draft, events: GameEvent[]): void {
  const player = d.turn;
  d.turnNumber++;
  d.turn = opponent(player);
  d.phase = { kind: 'place' };
  events.push({ type: 'turnEnded', player, next: d.turn, turnNumber: d.turnNumber });
  if (d.config.turnLimit > 0 && d.turnNumber >= d.config.turnLimit) {
    draw(d, events, 'turnLimit');
  } else if (!canPlace(d, d.turn)) {
    draw(d, events, 'snowedIn');
  }
}

function canPlace(d: Draft, player: Player): boolean {
  const supply = d.supply[player];
  return supply.snowball + supply.snowman > 0 && d.board.includes(null);
}

function win(d: Draft, events: GameEvent[], winner: Player, reason: WinReason): void {
  d.turnNumber++;
  d.phase = { kind: 'over', winner, reason };
  events.push({ type: 'gameOver', winner, reason });
}

function draw(d: Draft, events: GameEvent[], reason: DrawReason): void {
  d.phase = { kind: 'over', winner: null, reason };
  events.push({ type: 'gameOver', winner: null, reason });
}
