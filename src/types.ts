export type Player = 'frost' | 'holly';

export type Kind = 'snowball' | 'snowman';

export interface Piece {
  readonly owner: Player;
  readonly kind: Kind;
}

/** A square: empty, a tree (a permanent obstacle) or a piece. */
export type Cell = null | 'tree' | Piece;

export interface Supply {
  snowball: number;
  snowman: number;
}

export interface Config {
  /** The board is size × size squares (3–26). */
  size: number;
  /** Squares holding a tree, e.g. ['d4']. Trees block placement, pushes and rows. */
  trees: readonly string[];
  /** Snowballs each player starts with. */
  snowballs: number;
  /** Length of a row that builds a snowman or wins a parade. Also the snowball cost of a snowman. */
  lineLength: number;
  /** Building this many snowmen wins (a snowman family). 0 turns this off. */
  snowmenToWin: number;
  /** The game is drawn once this many turns have been played. 0 turns this off. */
  turnLimit: number;
}

export type WinReason = 'parade' | 'family';
export type DrawReason = 'turnLimit' | 'snowedIn';

export type Phase =
  /** The player to move places a piece. */
  | { readonly kind: 'place' }
  /** The player to move chooses which row of snowballs to build. Each option lists its squares in ascending order. */
  | { readonly kind: 'build'; readonly options: readonly (readonly number[])[] }
  /** The player to move takes one of their pieces (an option) back into their supply. */
  | { readonly kind: 'gather'; readonly options: readonly number[] }
  | { readonly kind: 'over'; readonly winner: Player; readonly reason: WinReason }
  | { readonly kind: 'over'; readonly winner: null; readonly reason: DrawReason };

/** Immutable, JSON-serialisable game state. Squares are indexed row * size + col, row 0 being rank 1. */
export interface GameState {
  readonly config: Readonly<Config>;
  readonly board: readonly Cell[];
  readonly supply: Readonly<Record<Player, Readonly<Supply>>>;
  /** Snowmen each player has built so far. */
  readonly built: Readonly<Record<Player, number>>;
  /** The player who makes the next move. */
  readonly turn: Player;
  /** Turns completed so far. */
  readonly turnNumber: number;
  readonly phase: Phase;
}

export type Move =
  | { readonly type: 'place'; readonly kind: Kind; readonly at: number }
  | { readonly type: 'build'; readonly line: readonly number[] }
  | { readonly type: 'gather'; readonly at: number };

export type GameEvent =
  | { type: 'placed'; player: Player; kind: Kind; at: number }
  | { type: 'pushed'; piece: Piece; from: number; to: number }
  | { type: 'fellOff'; piece: Piece; from: number }
  | { type: 'built'; player: Player; line: number[]; total: number }
  | { type: 'gathered'; player: Player; kind: Kind; from: number }
  | { type: 'turnEnded'; player: Player; next: Player; turnNumber: number }
  | { type: 'gameOver'; winner: Player | null; reason: WinReason | DrawReason };

export interface MoveResult {
  state: GameState;
  events: GameEvent[];
}
