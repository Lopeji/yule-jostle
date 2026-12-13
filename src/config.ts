import { MAX_SIZE, parseSquare, squareName, toIndex } from './board.ts';
import type { Config } from './types.ts';

export const DEFAULT_CONFIG: Readonly<Config> = Object.freeze({
  size: 7,
  trees: Object.freeze(['d4']),
  snowballs: 12,
  lineLength: 3,
  snowmenToWin: 4,
  turnLimit: 200,
});

/** The centre square of an odd-sized board. */
export function centreSquare(size: number): string {
  const mid = Math.floor(size / 2);
  return squareName(toIndex(mid, mid, size), size);
}

/**
 * Fill in defaults and validate. If `trees` is not given, odd-sized boards get
 * one tree in the centre and even-sized boards get none.
 */
export function makeConfig(overrides: Partial<Config> = {}): Config {
  const size = overrides.size ?? DEFAULT_CONFIG.size;
  const config: Config = {
    size,
    trees: [...(overrides.trees ?? (size % 2 === 1 ? [centreSquare(size)] : []))],
    snowballs: overrides.snowballs ?? DEFAULT_CONFIG.snowballs,
    lineLength: overrides.lineLength ?? DEFAULT_CONFIG.lineLength,
    snowmenToWin: overrides.snowmenToWin ?? DEFAULT_CONFIG.snowmenToWin,
    turnLimit: overrides.turnLimit ?? DEFAULT_CONFIG.turnLimit,
  };
  validateConfig(config);
  return config;
}

export function validateConfig(config: Config): void {
  const { size, trees, snowballs, lineLength, snowmenToWin, turnLimit } = config;
  const isInt = Number.isInteger;
  check(isInt(size) && size >= 3 && size <= MAX_SIZE, `size must be a whole number from 3 to ${MAX_SIZE}`);
  check(isInt(lineLength) && lineLength >= 2 && lineLength <= size, 'lineLength must be a whole number from 2 to size');
  check(isInt(snowballs) && snowballs >= lineLength, 'snowballs must be a whole number of at least lineLength');
  check(isInt(snowmenToWin) && snowmenToWin >= 0, 'snowmenToWin must be a whole number, 0 or more');
  check(isInt(turnLimit) && turnLimit >= 0, 'turnLimit must be a whole number, 0 or more');
  const seen = new Set<number>();
  for (const tree of trees) {
    const index = parseSquare(tree, size);
    check(!seen.has(index), `tree ${tree} is listed twice`);
    seen.add(index);
  }
  check(seen.size < size * size, 'trees cannot cover the whole board');
}

function check(condition: boolean, message: string): asserts condition {
  if (!condition) throw new RangeError(`Invalid config: ${message}`);
}
