import { FILES, geometryFor, squareName, toIndex } from './board.ts';
import { cellGlyph } from './position.ts';
import type { GameEvent, GameState, Player } from './types.ts';

const NAMES: Record<Player, string> = { frost: 'Frost', holly: 'Holly' };
const GLYPH_KEY: Record<Player, string> = { frost: 'o O f', holly: 'x X h' };

function frame(state: GameState, square: (i: number, level: number) => string): string {
  const { size, levels } = geometryFor(state.config);
  const width = String(size).length;
  const files = FILES.slice(0, size).split('').join(' ');
  const margin = ' '.repeat(width);
  const lines = [`${margin}  ${files}`];
  for (let row = size - 1; row >= 0; row--) {
    const glyphs: string[] = [];
    for (let col = 0; col < size; col++) {
      const i = toIndex(row, col, size);
      glyphs.push(levels[i] === 0 ? ' ' : square(i, levels[i]));
    }
    const rank = String(row + 1);
    lines.push(`${rank.padStart(width)}  ${glyphs.join(' ')}  ${rank}`);
  }
  lines.push(`${margin}  ${files}`);
  return lines.join('\n');
}

/** The board as text with file letters and rank numbers. Squares off the tree are blank. */
export function renderBoard(state: GameState): string {
  return frame(state, (i) => cellGlyph(state.board[i]));
}

/** The tree's levels (1 is the top), in the same frame as renderBoard. */
export function renderLevels(state: GameState): string {
  return frame(state, (_i, level) => String(level));
}

function plural(count: number, one: string, many: string): string {
  return `${count} ${count === 1 ? one : many}`;
}

/** Supplies, bells and whose move it is. */
export function renderStatus(state: GameState): string {
  const lines: string[] = [];
  for (const player of ['frost', 'holly'] as const) {
    const { supply, bells, captured } = state.players[player];
    let line = `${NAMES[player].padEnd(5)} (${GLYPH_KEY[player]})  supply: ${plural(supply.snowball, 'snowball', 'snowballs')}, ${plural(supply.snowman, 'snowman', 'snowmen')}`;
    if (state.config.bells > 0) line += `  ·  bells in hand ${bells}  ·  captured ${captured}`;
    lines.push(line);
  }
  const { phase } = state;
  const who = NAMES[state.turn];
  switch (phase.kind) {
    case 'hang':
      lines.push(`Turn ${state.turnNumber + 1}: ${who} has no bell on the tree and hangs one first`);
      break;
    case 'place':
      lines.push(`Turn ${state.turnNumber + 1}: ${who} to place a snowball or snowman`);
      break;
    case 'choose':
      lines.push(`${who} must choose: build a row${phase.pieces.length > 0 ? ' or gather a piece' : ''}`);
      break;
    case 'over':
      lines.push(resultText(state));
      break;
  }
  return lines.join('\n');
}

export function resultText(state: GameState): string {
  const { phase } = state;
  if (phase.kind !== 'over') return 'The game is still going';
  const after = `after ${plural(state.turnNumber, 'turn', 'turns')}`;
  switch (phase.reason) {
    case 'parade':
      return `${NAMES[phase.winner]} wins with three snowmen in a row ${after}!`;
    case 'family':
      return `${NAMES[phase.winner]} wins with every snowman on the tree ${after}!`;
    case 'jingle':
      return `${NAMES[phase.winner]} wins by capturing all the opposing bells ${after}!`;
    case 'turnLimit':
      return `Draw: the turn limit was reached ${after}`;
    case 'snowedIn':
      return `Draw: ${NAMES[state.turn]} has nowhere to play`;
  }
}

/** One line of commentary for an event, or '' for events that need none. */
export function describeEvent(event: GameEvent, size: number): string {
  const sq = (i: number) => squareName(i, size);
  switch (event.type) {
    case 'hung':
      return `${NAMES[event.player]} hangs a bell on ${sq(event.at)}`;
    case 'placed':
      return `${NAMES[event.player]} places a ${event.kind} on ${sq(event.at)}`;
    case 'pushed':
      return `${NAMES[event.piece.owner]}'s ${event.piece.kind} is jostled ${sq(event.from)} → ${sq(event.to)}`;
    case 'fellOff':
      return `${NAMES[event.piece.owner]}'s ${event.piece.kind} falls off the tree from ${sq(event.from)} and goes back to ${NAMES[event.piece.owner]}`;
    case 'captured':
      return `${NAMES[event.player]} knocks the opposing bell off ${sq(event.from)} and captures it`;
    case 'scooped': {
      const owner = NAMES[event.snowman.owner];
      const result = event.captured ? `${owner} captures it` : 'it goes back to its owner';
      return `${owner}'s snowman is jostled from ${sq(event.from)} onto the bell on ${sq(event.at)}: ${result}`;
    }
    case 'built': {
      const line = event.line;
      return `${NAMES[event.player]} builds ${sq(line[0])}-${sq(line[line.length - 1])}: ${plural(line.length, 'snowman', 'snowmen')} back to the supply`;
    }
    case 'gathered':
      return `${NAMES[event.player]} gathers the ${event.kind} on ${sq(event.from)}: a snowman back to the supply`;
    case 'turnEnded':
    case 'gameOver':
      return '';
  }
}
