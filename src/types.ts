export type Player = 'frost' | 'holly';

/** Snowballs and snowmen are placed from the supply and jostle; bells are hung on the tree. */
export type Kind = 'snowball' | 'snowman' | 'bell';
export type Placeable = 'snowball' | 'snowman';

export interface Piece {
  readonly owner: Player;
  readonly kind: Kind;
}

/** A square: empty or holding a piece. Squares that aren't on the tree are always empty. */
export type Cell = null | Piece;

export interface Config {
  /**
   * The tree, top row first, squares separated by spaces. `-` is not part of
   * the tree; a digit is a tree square and its level, 1 being the top.
   */
  layout: readonly string[];
  /** Pieces each player keeps in play. They all start as snowballs in the supply. */
  pieces: number;
  /** Bells each player owns. 0 plays without bells. */
  bells: number;
  /** The level bells are hung on (or the next level down with room). */
  bellLevel: number;
  /** Row length that builds snowmen or wins a parade. */
  lineLength: number;
  /** The game is drawn once this many turns have been played. 0, the default, means no limit. */
  turnLimit: number;
}

export interface Supply {
  snowball: number;
  snowman: number;
}

export interface PlayerState {
  /** Snowballs and snowmen ready to place. */
  readonly supply: Readonly<Supply>;
  /** Bells in hand: neither on the tree nor captured. */
  readonly bells: number;
  /** The opponent's bells this player has captured. */
  readonly captured: number;
}

export type WinReason = 'parade' | 'family' | 'jingle';
export type DrawReason = 'turnLimit' | 'snowedIn';

export type Phase =
  /** The player to move has no bell on the tree and must hang one on an option square. */
  | { readonly kind: 'hang'; readonly options: readonly number[] }
  /** The player to move places a snowball or snowman. */
  | { readonly kind: 'place' }
  /**
   * End of turn with more than one choice: build one of `rows` (each ascending),
   * or, if every piece is on the tree, gather one of `pieces`.
   */
  | { readonly kind: 'choose'; readonly rows: readonly (readonly number[])[]; readonly pieces: readonly number[] }
  | { readonly kind: 'over'; readonly winner: Player; readonly reason: WinReason }
  | { readonly kind: 'over'; readonly winner: null; readonly reason: DrawReason };

/** Immutable, JSON-serialisable game state. Squares are indexed row * size + col, row 0 being rank 1. */
export interface GameState {
  readonly config: Readonly<Config>;
  readonly board: readonly Cell[];
  readonly players: Readonly<Record<Player, PlayerState>>;
  /** The player who makes the next move. */
  readonly turn: Player;
  /** Turns completed so far. */
  readonly turnNumber: number;
  readonly phase: Phase;
}

export type Move =
  | { readonly type: 'hang'; readonly at: number }
  | { readonly type: 'place'; readonly kind: Placeable; readonly at: number }
  | { readonly type: 'build'; readonly line: readonly number[] }
  | { readonly type: 'gather'; readonly at: number };

export type GameEvent =
  | { type: 'hung'; player: Player; at: number }
  | { type: 'placed'; player: Player; kind: Placeable; at: number }
  | { type: 'pushed'; piece: Piece; from: number; to: number }
  /** Knocked off the tree: a snowball or snowman returns to its owner's supply, a bell to its owner's hand. */
  | { type: 'fellOff'; piece: Piece; from: number }
  /** The mover knocked the opponent's bell off the tree and keeps it. */
  | { type: 'captured'; player: Player; from: number }
  /** A snowman was pushed onto a bell: both leave the tree. The snowman's owner captures an opposing bell. */
  | { type: 'scooped'; snowman: Piece; from: number; bell: Piece; at: number; captured: boolean }
  | { type: 'built'; player: Player; line: number[]; snowballs: number }
  | { type: 'gathered'; player: Player; kind: Placeable; from: number }
  | { type: 'turnEnded'; player: Player; next: Player; turnNumber: number }
  | { type: 'gameOver'; winner: Player | null; reason: WinReason | DrawReason };

export interface MoveResult {
  state: GameState;
  events: GameEvent[];
}
