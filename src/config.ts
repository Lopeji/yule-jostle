import { geometryOf } from './board.ts';
import type { Config } from './types.ts';

/**
 * The standard tree: a 7×7 grid with stepped corners (37 squares), built up in
 * levels around the centre. Level 1 is the single top square, level 2 the 8
 * squares around it, level 3 the 16 squares around those, and level 4 the 12
 * squares at the foot of the tree.
 */
export const DEFAULT_LAYOUT: readonly string[] = Object.freeze([
  '- - 4 4 4 - -',
  '- 3 3 3 3 3 -',
  '4 3 2 2 2 3 4',
  '4 3 2 1 2 3 4',
  '4 3 2 2 2 3 4',
  '- 3 3 3 3 3 -',
  '- - 4 4 4 - -',
]);

export const DEFAULT_CONFIG: Readonly<Config> = Object.freeze({
  layout: DEFAULT_LAYOUT,
  pieces: 8,
  bells: 3,
  bellLevel: 2,
  lineLength: 3,
  turnLimit: 0,
});

/** Fill in defaults and validate. */
export function makeConfig(overrides: Partial<Config> = {}): Config {
  const config: Config = {
    layout: [...(overrides.layout ?? DEFAULT_CONFIG.layout)],
    pieces: overrides.pieces ?? DEFAULT_CONFIG.pieces,
    bells: overrides.bells ?? DEFAULT_CONFIG.bells,
    bellLevel: overrides.bellLevel ?? DEFAULT_CONFIG.bellLevel,
    lineLength: overrides.lineLength ?? DEFAULT_CONFIG.lineLength,
    turnLimit: overrides.turnLimit ?? DEFAULT_CONFIG.turnLimit,
  };
  validateConfig(config);
  return config;
}

export function validateConfig(config: Config): void {
  const { pieces, bells, bellLevel, lineLength, turnLimit } = config;
  const geometry = geometryOf(config.layout);
  const isInt = Number.isInteger;
  check(isInt(lineLength) && lineLength >= 2 && lineLength <= geometry.size, 'lineLength must be a whole number from 2 to the board size');
  check(isInt(pieces) && pieces >= lineLength, 'pieces must be a whole number of at least lineLength');
  check(isInt(bells) && bells >= 0, 'bells must be a whole number, 0 or more');
  check(isInt(bellLevel) && bellLevel >= 1 && bellLevel <= geometry.maxLevel, 'bellLevel must be one of the layout\'s levels');
  check(isInt(turnLimit) && turnLimit >= 0, 'turnLimit must be a whole number, 0 or more');
  check(geometry.squares.length > 2 * (pieces + Math.min(bells, 1)), 'the tree is too small for that many pieces');
}

function check(condition: boolean, message: string): asserts condition {
  if (!condition) throw new RangeError(`Invalid config: ${message}`);
}
