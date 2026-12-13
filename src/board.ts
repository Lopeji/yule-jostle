import type { Cell, Kind, Piece, Player } from './types.ts';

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
  return cell !== null && cell !== undefined && cell !== 'tree';
}

const windowCache = new Map<string, readonly (readonly number[])[]>();

/**
 * Every run of `length` consecutive squares in a straight line
 * (horizontal, vertical or diagonal). Each run lists its squares in ascending order.
 */
export function lineWindows(size: number, length: number): readonly (readonly number[])[] {
  const key = `${size}:${length}`;
  let windows = windowCache.get(key);
  if (!windows) {
    const list: number[][] = [];
    for (let row = 0; row < size; row++) {
      for (let col = 0; col < size; col++) {
        for (const [dr, dc] of LINE_DIRECTIONS) {
          if (!inBounds(row + dr * (length - 1), col + dc * (length - 1), size)) continue;
          const run: number[] = [];
          for (let k = 0; k < length; k++) run.push(toIndex(row + dr * k, col + dc * k, size));
          list.push(run);
        }
      }
    }
    windows = list;
    windowCache.set(key, windows);
  }
  return windows;
}

/** Runs of `length` squares that all hold `player`'s pieces of `kind`. */
export function findRows(
  board: readonly Cell[],
  size: number,
  length: number,
  player: Player,
  kind: Kind,
): number[][] {
  const rows: number[][] = [];
  for (const run of lineWindows(size, length)) {
    if (run.every((i) => {
      const cell = board[i];
      return isPiece(cell) && cell.owner === player && cell.kind === kind;
    })) {
      rows.push([...run]);
    }
  }
  return rows;
}
