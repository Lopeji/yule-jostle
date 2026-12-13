import {
  DIRECTIONS,
  colOf,
  findRows,
  geometryFor,
  isPiece,
  isRowPiece,
  onTree,
  rowOf,
  squareName,
  toIndex,
} from './board.ts';
import type { Geometry } from './board.ts';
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
  Placeable,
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
  const geometry = geometryFor(config);
  const fresh = () => ({ supply: { snowball: config.pieces, snowman: 0 }, bells: config.bells, captured: 0 });
  const draft: Draft = {
    config,
    board: new Array<Cell>(geometry.size * geometry.size).fill(null),
    players: { frost: fresh(), holly: fresh() },
    turn: firstPlayer,
    turnNumber: 0,
    phase: { kind: 'place' },
  };
  beginTurn(draft);
  return draft;
}

/**
 * Put a state at the start of `state.turn`'s turn: the player hangs a bell
 * first if they have none on the tree. Used when setting up positions.
 */
export function startOfTurn(state: GameState): GameState {
  const draft = draftOf(state);
  beginTurn(draft);
  return draft;
}

export function isGameOver(state: GameState): boolean {
  return state.phase.kind === 'over';
}

/** The winner, or null while the game is running or if it was drawn. */
export function winnerOf(state: GameState): Player | null {
  return state.phase.kind === 'over' ? state.phase.winner : null;
}

/** Squares holding `player`'s snowballs and snowmen, ascending. */
export function rowPiecesOf(board: readonly Cell[], player: Player): number[] {
  return board.flatMap((cell, i) => (isRowPiece(cell, player) ? [i] : []));
}

/** Where `player`'s bell hangs, or -1. */
export function bellOf(board: readonly Cell[], player: Player): number {
  return board.findIndex((cell) => isPiece(cell) && cell.owner === player && cell.kind === 'bell');
}

export function legalMoves(state: GameState): Move[] {
  const { phase } = state;
  switch (phase.kind) {
    case 'over':
      return [];
    case 'hang':
      return phase.options.map((at) => ({ type: 'hang', at }));
    case 'choose':
      return [
        ...phase.rows.map((line): Move => ({ type: 'build', line: [...line] })),
        ...phase.pieces.map((at): Move => ({ type: 'gather', at })),
      ];
    case 'place': {
      const { supply } = state.players[state.turn];
      const moves: Move[] = [];
      for (const at of geometryFor(state.config).squares) {
        if (state.board[at] !== null) continue;
        if (supply.snowball > 0) moves.push({ type: 'place', kind: 'snowball', at });
        if (supply.snowman > 0) moves.push({ type: 'place', kind: 'snowman', at });
      }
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
    case 'hang':
      hang(draft, move.at, events);
      break;
    case 'place':
      place(draft, move.kind, move.at, events);
      break;
    case 'build':
      chooseRow(draft, move.line, events);
      break;
    case 'gather':
      chooseGather(draft, move.at, events);
      break;
    default:
      throw new IllegalMoveError(`Unknown move type "${(move as { type?: unknown }).type}"`);
  }
  return { state: draft, events };
}

// ---------------------------------------------------------------------------
// Internals. A Draft is a private, mutable copy of a GameState that applyMove
// works on. Piece objects are shared between states and never mutated.

interface DraftPlayer {
  supply: Supply;
  bells: number;
  captured: number;
}

interface Draft {
  config: Readonly<Config>;
  board: Cell[];
  players: Record<Player, DraftPlayer>;
  turn: Player;
  turnNumber: number;
  phase: Phase;
}

function draftOf(state: GameState): Draft {
  const copy = (p: Player): DraftPlayer => ({ ...state.players[p], supply: { ...state.players[p].supply } });
  return {
    config: state.config,
    board: state.board.slice(),
    players: { frost: copy('frost'), holly: copy('holly') },
    turn: state.turn,
    turnNumber: state.turnNumber,
    phase: state.phase,
  };
}

function wrongPhase(d: Draft, attempted: Move['type']): IllegalMoveError {
  const wanted = d.phase.kind === 'over' ? 'no move (the game is over)' : `a "${d.phase.kind}" move`;
  return new IllegalMoveError(`${d.turn} must make ${wanted}, not a "${attempted}" move`);
}

function name(d: Draft, at: number): string {
  return Number.isInteger(at) && at >= 0 && at < d.board.length ? squareName(at, geometryFor(d.config).size) : String(at);
}

/** Start the current player's turn: hang a bell first if they have none on the tree. */
function beginTurn(d: Draft): void {
  const me = d.turn;
  if (d.config.bells > 0 && d.players[me].bells > 0 && bellOf(d.board, me) < 0) {
    const options = hangOptions(d);
    if (options.length > 0) {
      d.phase = { kind: 'hang', options };
      return;
    }
  }
  d.phase = { kind: 'place' };
}

/** Empty squares on the bell level, or on the first level below it that has room. */
function hangOptions(d: Draft): number[] {
  const geometry = geometryFor(d.config);
  for (let level = d.config.bellLevel; level <= geometry.maxLevel; level++) {
    const options = geometry.squares.filter((i) => geometry.levels[i] === level && d.board[i] === null);
    if (options.length > 0) return options;
  }
  return [];
}

function hang(d: Draft, at: number, events: GameEvent[]): void {
  const phase = d.phase;
  if (phase.kind !== 'hang') throw wrongPhase(d, 'hang');
  if (!phase.options.includes(at)) {
    throw new IllegalMoveError(`${d.turn} can't hang a bell on ${name(d, at)}`);
  }
  d.board[at] = Object.freeze({ owner: d.turn, kind: 'bell' });
  d.players[d.turn].bells--;
  events.push({ type: 'hung', player: d.turn, at });
  d.phase = { kind: 'place' }; // hanging a bell jostles nothing
}

function place(d: Draft, kind: Placeable, at: number, events: GameEvent[]): void {
  if (d.phase.kind !== 'place') throw wrongPhase(d, 'place');
  const geometry = geometryFor(d.config);
  if (kind !== 'snowball' && kind !== 'snowman') throw new IllegalMoveError(`Can't place a "${kind}"`);
  if (!Number.isInteger(at) || at < 0 || at >= d.board.length || geometry.levels[at] === 0) {
    throw new IllegalMoveError(`${name(d, at)} is not on the tree`);
  }
  if (d.board[at] !== null) throw new IllegalMoveError(`${name(d, at)} is not empty`);
  const { supply } = d.players[d.turn];
  if (supply[kind] <= 0) throw new IllegalMoveError(`${d.turn} has no ${kind} to place`);

  supply[kind]--;
  const piece: Piece = Object.freeze({ owner: d.turn, kind });
  d.board[at] = piece;
  events.push({ type: 'placed', player: d.turn, kind, at });
  jostle(d, geometry, at, piece, events);
  endOfPlacement(d, geometry, events);
}

/**
 * Push every neighbour of `at` one square straight away from it. Pushes never
 * chain, and each neighbour's destination is a different square two steps
 * out, so the order of pushes doesn't matter.
 */
function jostle(d: Draft, geometry: Geometry, at: number, pusher: Piece, events: GameEvent[]): void {
  const { size, levels } = geometry;
  const row = rowOf(at, size);
  const col = colOf(at, size);
  const mover = d.turn;

  for (const [dr, dc] of DIRECTIONS) {
    if (!onTree(geometry, row + dr, col + dc)) continue;
    const from = toIndex(row + dr, col + dc, size);
    const target = d.board[from];
    if (!isPiece(target)) continue;
    if (pusher.kind === 'snowball' && target.kind === 'snowman') continue; // snowballs can't move snowmen

    // Off the tree: off the grid, or onto a square that isn't part of the tree.
    if (!onTree(geometry, row + 2 * dr, col + 2 * dc)) {
      d.board[from] = null;
      if (target.kind === 'bell' && target.owner !== mover) {
        d.players[mover].captured++;
        events.push({ type: 'captured', player: mover, from });
      } else {
        if (target.kind === 'bell') d.players[target.owner].bells++;
        else d.players[target.owner].supply[target.kind]++;
        events.push({ type: 'fellOff', piece: target, from });
      }
      continue;
    }

    const to = toIndex(row + 2 * dr, col + 2 * dc, size);
    const occupant = d.board[to];
    if (target.kind === 'bell' && levels[to] < levels[from]) continue; // bells never move up the tree
    if (occupant === null) {
      d.board[to] = target;
      d.board[from] = null;
      events.push({ type: 'pushed', piece: target, from, to });
    } else if (target.kind === 'snowman' && occupant.kind === 'bell') {
      scoop(d, from, target, to, occupant, events);
    }
    // Any other occupied square blocks the push.
  }
}

/** A snowman pushed onto a bell: the snowman returns to its owner's supply and takes the bell with it. */
function scoop(d: Draft, from: number, snowman: Piece, at: number, bell: Piece, events: GameEvent[]): void {
  d.board[from] = null;
  d.board[at] = null;
  d.players[snowman.owner].supply.snowman++;
  const captured = bell.owner !== snowman.owner;
  if (captured) d.players[snowman.owner].captured++;
  else d.players[bell.owner].bells++;
  events.push({ type: 'scooped', snowman, from, bell, at, captured });
}

function countOnTree(board: readonly Cell[], player: Player, kind: Placeable): number {
  return board.reduce((n, cell) => n + (isPiece(cell) && cell.owner === player && cell.kind === kind ? 1 : 0), 0);
}

function endOfPlacement(d: Draft, geometry: Geometry, events: GameEvent[]): void {
  const { config } = d;
  const me = d.turn;
  const opp = opponent(me);

  // Wins are checked once every push has finished. The mover's wins come first.
  if (config.bells > 0 && d.players[me].captured >= config.bells) return win(d, events, me, 'jingle');
  const parades = findRows(d.board, geometry, config.lineLength, me, (kinds) => kinds.every((k) => k === 'snowman'));
  if (parades.length > 0) return win(d, events, me, 'parade');
  if (countOnTree(d.board, me, 'snowman') >= config.pieces) return win(d, events, me, 'family');
  if (config.bells > 0 && d.players[opp].captured >= config.bells) return win(d, events, opp, 'jingle');

  // Then the mover must build a row, or, with every piece on the tree, gather one piece.
  const rows = findRows(d.board, geometry, config.lineLength, me, (kinds) => kinds.includes('snowball'));
  const { supply } = d.players[me];
  const pieces = supply.snowball + supply.snowman === 0 ? rowPiecesOf(d.board, me) : [];
  if (rows.length + pieces.length === 0) return endTurn(d, events);
  if (rows.length === 1 && pieces.length === 0) return build(d, rows[0], events);
  if (rows.length === 0 && pieces.length === 1) return gather(d, pieces[0], events);
  d.phase = { kind: 'choose', rows, pieces };
}

function chooseRow(d: Draft, line: readonly number[], events: GameEvent[]): void {
  const phase = d.phase;
  if (phase.kind !== 'choose') throw wrongPhase(d, 'build');
  const wanted = [...line].sort((a, b) => a - b).join(',');
  const row = phase.rows.find((option) => option.join(',') === wanted);
  if (!row) throw new IllegalMoveError(`That is not a row ${d.turn} can build`);
  build(d, row, events);
}

function chooseGather(d: Draft, at: number, events: GameEvent[]): void {
  const phase = d.phase;
  if (phase.kind !== 'choose') throw wrongPhase(d, 'gather');
  if (!phase.pieces.includes(at)) throw new IllegalMoveError(`${d.turn} can't gather ${name(d, at)}`);
  gather(d, at, events);
}

/** Every piece in the row goes to the supply as a snowman: snowballs are rolled up, snowmen simply return. */
function build(d: Draft, line: readonly number[], events: GameEvent[]): void {
  let snowballs = 0;
  for (const i of line) {
    if ((d.board[i] as Piece).kind === 'snowball') snowballs++;
    d.board[i] = null;
  }
  d.players[d.turn].supply.snowman += line.length;
  events.push({ type: 'built', player: d.turn, line: [...line], snowballs });
  endTurn(d, events);
}

/** Take one piece back to the supply as a snowman (a snowball is rolled up; a snowman stays one). */
function gather(d: Draft, at: number, events: GameEvent[]): void {
  const piece = d.board[at];
  if (!isPiece(piece) || piece.kind === 'bell') throw new Error(`Engine bug: nothing to gather on ${at}`);
  d.board[at] = null;
  d.players[d.turn].supply.snowman++;
  events.push({ type: 'gathered', player: d.turn, kind: piece.kind, from: at });
  endTurn(d, events);
}

function endTurn(d: Draft, events: GameEvent[]): void {
  const player = d.turn;
  d.turnNumber++;
  d.turn = opponent(player);
  events.push({ type: 'turnEnded', player, next: d.turn, turnNumber: d.turnNumber });
  if (d.config.turnLimit > 0 && d.turnNumber >= d.config.turnLimit) return draw(d, events, 'turnLimit');
  beginTurn(d);
  if (d.phase.kind === 'place' && !canPlace(d)) draw(d, events, 'snowedIn');
}

function canPlace(d: Draft): boolean {
  const { supply } = d.players[d.turn];
  return supply.snowball + supply.snowman > 0 && geometryFor(d.config).squares.some((i) => d.board[i] === null);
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
