import { FILES, squareName } from './board.ts';
import { toDiagram } from './position.ts';
import type { GameEvent, GameState, Player } from './types.ts';

const NAMES: Record<Player, string> = { frost: 'Frost', holly: 'Holly' };
const GLYPH_KEY: Record<Player, string> = { frost: 'o/O', holly: 'x/X' };

/** The board as text with file letters and rank numbers. */
export function renderBoard(state: GameState): string {
  const { size } = state.config;
  const width = String(size).length;
  const files = FILES.slice(0, size).split('').join(' ');
  const margin = ' '.repeat(width);
  const lines = [`${margin}  ${files}`];
  toDiagram(state).forEach((row, r) => {
    const rank = String(size - r);
    lines.push(`${rank.padStart(width)}  ${row}  ${rank}`);
  });
  lines.push(`${margin}  ${files}`);
  return lines.join('\n');
}

function plural(count: number, word: string): string {
  return `${count} ${word}${count === 1 ? '' : 's'}`;
}

/** Supplies, snowmen built and whose move it is. */
export function renderStatus(state: GameState): string {
  const lines: string[] = [];
  for (const player of ['frost', 'holly'] as const) {
    const s = state.supply[player];
    const snowmen = s.snowman === 1 ? '1 snowman' : `${s.snowman} snowmen`;
    lines.push(
      `${NAMES[player].padEnd(5)} (${GLYPH_KEY[player]})  supply: ${plural(s.snowball, 'snowball')}, ${snowmen}  ·  built ${state.built[player]}`,
    );
  }
  const { phase } = state;
  const who = NAMES[state.turn];
  switch (phase.kind) {
    case 'place':
      lines.push(`Turn ${state.turnNumber + 1}: ${who} to place a piece`);
      break;
    case 'build':
      lines.push(`${who} has several rows of snowballs: choose one to build`);
      break;
    case 'gather':
      lines.push(`${who}'s supply is empty: gather one of your pieces from the board`);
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
  switch (phase.reason) {
    case 'parade':
      return `${NAMES[phase.winner]} wins with a snowman parade after ${state.turnNumber} turns!`;
    case 'family':
      return `${NAMES[phase.winner]} wins with a snowman family after ${state.turnNumber} turns!`;
    case 'turnLimit':
      return `Draw: the snow melted after ${state.turnNumber} turns`;
    case 'snowedIn':
      return `Draw: ${NAMES[state.turn]} is snowed in with nowhere to play`;
  }
}

/** One line of commentary for an event, or '' for events that need none. */
export function describeEvent(event: GameEvent, size: number): string {
  const sq = (i: number) => squareName(i, size);
  switch (event.type) {
    case 'placed':
      return `${NAMES[event.player]} places a ${event.kind} on ${sq(event.at)}`;
    case 'pushed':
      return `${NAMES[event.piece.owner]}'s ${event.piece.kind} is jostled ${sq(event.from)} → ${sq(event.to)}`;
    case 'fellOff':
      return `${NAMES[event.piece.owner]}'s ${event.piece.kind} tumbles off the board from ${sq(event.from)}`;
    case 'built': {
      const line = event.line;
      return `${NAMES[event.player]} rolls ${sq(line[0])}-${sq(line[line.length - 1])} into a snowman (${event.total} built)`;
    }
    case 'gathered':
      return `${NAMES[event.player]} gathers a ${event.kind} from ${sq(event.from)}`;
    case 'turnEnded':
      return '';
    case 'gameOver':
      return '';
  }
}
