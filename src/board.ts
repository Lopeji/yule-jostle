import type { Cell, Config, Kind, Piece, Player } from './types.ts';

/** The eight neighbouring directions as [dRow, dCol]. */
export const DIRECTIONS: readonly (readonly [number, number])[] = [
  [-1, -1], [-1, 0], [-1, 1],
  [0, -1], [0, 1],
  [1, -1], [1, 0], [1, 1],
];

/** One direction per row orientation: horizontal, vertical and the two diagonals. */
export const LINE_DIRECTIONS: readonly (readonly [number, number])[] = [
  [0, 1], [1, 0], [1, 1], [1, -1],
];

export const FILES = 'abcdefghijklmnopqrstuvwxyz';
export const MAX_SIZE = FILES.length;

export function toIndex(row: number, col: number, size: number): number {
  return row * size + col;
}

export function rowOf(index: number, size: number): number {
  return Math.floor(index / size);
}

export function colOf(index: number, size: number): number {
  return index % size;
}

export function inBounds(row: number, col: number, size: number): boolean {
  return row >= 0 && row < size && col >= 0 && col < size;
}

/** Algebraic square name: files a, b, c… left to right; ranks 1, 2, 3… bottom to top. */
export function squareName(index: number, size: number): string {
  return `${FILES[colOf(index, size)]}${rowOf(index, size) + 1}`;
}

export function parseSquare(name: string, size: number): number {
  const match = /^([a-z])(\d{1,2})$/.exec(name.trim().toLowerCase());
  if (!match) throw new RangeError(`Not a square: "${name}"`);
  const col = FILES.indexOf(match[1]);
  const row = Number(match[2]) - 1;
  if (!inBounds(row, col, size)) {
    throw new RangeError(`${name} is not on a ${size}×${size} board`);
  }
  return toIndex(row, col, size);
}

export function isPiece(cell: Cell | undefined): cell is Piece {
  return cell !== null && cell !== undefined;
}

/** Is this piece one of `player`'s snowballs or snowmen (the pieces that count in rows)? */
export function isRowPiece(cell: Cell | undefined, player: Player): cell is Piece {
  return isPiece(cell) && cell.owner === player && cell.kind !== 'bell';
}

export interface Geometry {
  readonly size: number;
  /** Level of every square: 1 is the top of the tree, 0 means not part of the tree. */
  readonly levels: readonly number[];
  readonly maxLevel: number;
  /** The squares on the tree, ascending. */
  readonly squares: readonly number[];
}

const geometryCache = new Map<string, Geometry>();

/** Read a layout (see Config.layout). Throws RangeError if it is malformed. */
export function geometryOf(layout: readonly string[]): Geometry {
  const key = layout.join('/');
  const cached = geometryCache.get(key);
  if (cached) return cached;

  const rows = layout.map((row) => row.trim()).filter((row) => row.length > 0).map((row) => row.split(/\s+/));
  const size = rows.length;
  if (size < 3 || size > MAX_SIZE) throw new RangeError(`A layout needs 3 to ${MAX_SIZE} rows`);
  const levels = new Array<number>(size * size).fill(0);
  rows.forEach((tokens, r) => {
    if (tokens.length !== size) {
      throw new RangeError(`Layout row ${r + 1} has ${tokens.length} squares; expected ${size}`);
    }
    tokens.forEach((token, col) => {
      if (token === '-') return;
      if (!/^[1-9]$/.test(token)) throw new RangeError(`Layout squares must be "-" or 1–9, not "${token}"`);
      levels[toIndex(size - 1 - r, col, size)] = Number(token);
    });
  });
  const squares = levels.flatMap((level, i) => (level > 0 ? [i] : []));
  if (squares.length === 0) throw new RangeError('The layout has no tree squares');
  const geometry: Geometry = { size, levels, maxLevel: Math.max(...levels), squares };
  geometryCache.set(key, geometry);
  return geometry;
}

export function geometryFor(config: Pick<Config, 'layout'>): Geometry {
  return geometryOf(config.layout);
}

/** Is (row, col) a square of the tree? Off-grid and `-` squares are not. */
export function onTree(geometry: Geometry, row: number, col: number): boolean {
  return inBounds(row, col, geometry.size) && geometry.levels[toIndex(row, col, geometry.size)] > 0;
}

const windowCache = new Map<string, readonly (readonly number[])[]>();

/**
 * Every run of `length` consecutive tree squares in a straight line
 * (horizontal, vertical or diagonal), each listed in ascending order.
 */
export function lineWindows(geometry: Geometry, length: number): readonly (readonly number[])[] {
  const key = `${geometry.levels.join('')}:${geometry.size}:${length}`;
  let windows = windowCache.get(key);
  if (!windows) {
    const { size } = geometry;
    const list: number[][] = [];
    for (let row = 0; row < size; row++) {
      for (let col = 0; col < size; col++) {
        for (const [dr, dc] of LINE_DIRECTIONS) {
          const run: number[] = [];
          for (let k = 0; k < length && onTree(geometry, row + dr * k, col + dc * k); k++) {
            run.push(toIndex(row + dr * k, col + dc * k, size));
          }
          if (run.length === length) list.push(run);
        }
      }
    }
    windows = list;
    windowCache.set(key, windows);
  }
  return windows;
}

/** Runs of `length` squares that all hold `player`'s snowballs or snowmen and satisfy `test`. */
export function findRows(
  board: readonly Cell[],
  geometry: Geometry,
  length: number,
  player: Player,
  test: (kinds: readonly Kind[]) => boolean,
): number[][] {
  const rows: number[][] = [];
  for (const run of lineWindows(geometry, length)) {
    if (!run.every((i) => isRowPiece(board[i], player))) continue;
    if (test(run.map((i) => (board[i] as Piece).kind))) rows.push([...run]);
  }
  return rows;
}
