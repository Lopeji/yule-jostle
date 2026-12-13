import { colOf, parseSquare, rowOf, squareName, toIndex } from './board.ts';
import type { Move } from './types.ts';

/** `c3` snowball, `c3+` snowman, `bell c4`, `build a1-c1`, `gather c3`. */
export function formatMove(move: Move, size: number): string {
  switch (move.type) {
    case 'hang':
      return `bell ${squareName(move.at, size)}`;
    case 'place':
      return squareName(move.at, size) + (move.kind === 'snowman' ? '+' : '');
    case 'build': {
      const line = [...move.line].sort((a, b) => a - b);
      return `build ${squareName(line[0], size)}-${squareName(line[line.length - 1], size)}`;
    }
    case 'gather':
      return `gather ${squareName(move.at, size)}`;
  }
}

/** Read a move written in the notation formatMove produces. Throws SyntaxError or RangeError. */
export function parseMove(text: string, size: number): Move {
  const input = text.trim().toLowerCase().replace(/\s+/g, ' ');
  let match: RegExpExecArray | null;
  if ((match = /^([a-z]\d{1,2})(\+?)$/.exec(input))) {
    return { type: 'place', kind: match[2] ? 'snowman' : 'snowball', at: parseSquare(match[1], size) };
  }
  if ((match = /^(?:bell|hang) ([a-z]\d{1,2})$/.exec(input))) {
    return { type: 'hang', at: parseSquare(match[1], size) };
  }
  if ((match = /^build ([a-z]\d{1,2}) ?- ?([a-z]\d{1,2})$/.exec(input))) {
    return { type: 'build', line: squaresBetween(parseSquare(match[1], size), parseSquare(match[2], size), size) };
  }
  if ((match = /^gather ([a-z]\d{1,2})$/.exec(input))) {
    return { type: 'gather', at: parseSquare(match[1], size) };
  }
  throw new SyntaxError(`Can't read "${text}". Try "c3", "c3+", "bell c4", "build a1-c1" or "gather c3".`);
}

/** The squares on the straight line from a to b inclusive, ascending. */
function squaresBetween(a: number, b: number, size: number): number[] {
  const row = rowOf(a, size);
  const col = colOf(a, size);
  const dRow = rowOf(b, size) - row;
  const dCol = colOf(b, size) - col;
  if (a === b || (dRow !== 0 && dCol !== 0 && Math.abs(dRow) !== Math.abs(dCol))) {
    throw new SyntaxError(`${squareName(a, size)}-${squareName(b, size)} is not a straight row`);
  }
  const steps = Math.max(Math.abs(dRow), Math.abs(dCol));
  const squares: number[] = [];
  for (let k = 0; k <= steps; k++) {
    squares.push(toIndex(row + Math.sign(dRow) * k, col + Math.sign(dCol) * k, size));
  }
  return squares.sort((x, y) => x - y);
}
