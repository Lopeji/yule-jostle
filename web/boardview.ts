/**
 * The board as SVG: a stepped snowy tree seen from above, with layers for
 * highlights under the pieces, the pieces themselves, highlights over them,
 * and short-lived effects. Hovering only ever touches the highlight layers, so
 * a running push animation is never restarted.
 */
import { FILES, colOf, geometryFor, rowOf } from '../src/index.ts';
import type { GameEvent, GameState, Geometry, Kind, Piece, Player } from '../src/index.ts';
import { spriteUse, starPath } from './art.ts';

const SVG_NS = 'http://www.w3.org/2000/svg';
/** One square, in SVG user units. */
export const CELL = 100;
/** Room around the tree for the file letters and rank numbers. */
const MARGIN = 50;

const TIER_COLORS = ['#4c9f76', '#33805c', '#225f44', '#143d2c', '#0f3022', '#0b2519'];

export interface BoardView {
  readonly svg: SVGSVGElement;
  /** Draw the pieces of `state`; animate `events` (the move that led here) unless motion is reduced. */
  setState(state: GameState, events?: readonly GameEvent[]): void;
  /** Replace the highlights under and over the pieces. */
  setOverlay(under: string, over: string): void;
  /** The tree square under a screen point, or null. */
  squareAt(clientX: number, clientY: number): number | null;
  /** Centre of a square (may be off the grid) in SVG units. */
  center(row: number, col: number): { x: number; y: number };
  readonly geometry: Geometry;
}

export function reducedMotion(): boolean {
  return typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches;
}

function el<K extends keyof SVGElementTagNameMap>(name: K, attrs: Record<string, string> = {}): SVGElementTagNameMap[K] {
  const node = document.createElementNS(SVG_NS, name);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  return node;
}

export function createBoardView(svg: SVGSVGElement, state: GameState): BoardView {
  const geometry = geometryFor(state.config);
  const { size, levels } = geometry;
  const total = size * CELL + 2 * MARGIN;
  svg.setAttribute('viewBox', `0 0 ${total} ${total}`);
  svg.setAttribute('preserveAspectRatio', 'xMidYMid meet');
  svg.textContent = '';

  const center = (row: number, col: number) => ({
    x: MARGIN + col * CELL + CELL / 2,
    y: MARGIN + (size - 1 - row) * CELL + CELL / 2,
  });
  const centerOf = (i: number) => center(rowOf(i, size), colOf(i, size));
  const levelAt = (row: number, col: number) =>
    row >= 0 && row < size && col >= 0 && col < size ? levels[row * size + col] : 0;

  // --- The tree ------------------------------------------------------------
  const tree = el('g', { class: 'tree' });
  let shadowPath = '';
  let tiers = '';
  let lips = '';
  let ledges = '';
  for (const i of geometry.squares) {
    const row = rowOf(i, size);
    const col = colOf(i, size);
    const level = levels[i];
    const x = MARGIN + col * CELL;
    const y = MARGIN + (size - 1 - row) * CELL;
    shadowPath += `M${x + 7} ${y + 10}h${CELL}v${CELL}h${-CELL}Z`;
    const fill = TIER_COLORS[Math.min(level - 1, TIER_COLORS.length - 1)];
    tiers += `<rect class="sq" x="${x}" y="${y}" width="${CELL}" height="${CELL}" fill="${fill}"/>`;
    // Each edge that steps down to a lower tier (or off the tree) gets a snowy lip.
    const edges: [number, number, string][] = [
      [row + 1, col, `M${x} ${y + 3}h${CELL}`], // up on screen
      [row - 1, col, `M${x} ${y + CELL - 3}h${CELL}`],
      [row, col - 1, `M${x + 3} ${y}v${CELL}`],
      [row, col + 1, `M${x + CELL - 3} ${y}v${CELL}`],
    ];
    for (const [r, c, d] of edges) {
      const next = levelAt(r, c);
      if (next === 0 || next > level) lips += d;
      if (next > level) {
        // A soft shadow on the lower tier, just past the lip.
        const dx = c - col;
        const dy = -(r - row);
        ledges += `<path d="${d}" transform="translate(${dx * 9} ${dy * 9})"/>`;
      }
    }
  }
  const top = geometry.squares.find((i) => levels[i] === 1);
  let star = '';
  if (top !== undefined) {
    const { x, y } = centerOf(top);
    star = `<g class="star" transform="translate(${x} ${y})">
      <circle r="46" fill="url(#yj-g-glow)"/>
      <path d="${starPath(34, 14)}" fill="url(#yj-g-star)" stroke="#b07a12" stroke-width="2.5" stroke-linejoin="round" opacity=".9"/>
    </g>`;
  }
  let coords = '';
  for (let k = 0; k < size; k++) {
    const file = FILES[k];
    const rank = String(k + 1);
    const cx = MARGIN + k * CELL + CELL / 2;
    const ry = MARGIN + (size - 1 - k) * CELL + CELL / 2;
    coords += `<text x="${cx}" y="${MARGIN / 2}">${file}</text><text x="${cx}" y="${total - MARGIN / 2}">${file}</text>`;
    coords += `<text x="${MARGIN / 2}" y="${ry}">${rank}</text><text x="${total - MARGIN / 2}" y="${ry}">${rank}</text>`;
  }
  tree.innerHTML = `
    <path d="${shadowPath}" fill="#01060f" opacity=".45"/>
    ${tiers}
    <rect x="${MARGIN}" y="${MARGIN}" width="${size * CELL}" height="${size * CELL}" fill="url(#yj-needles)" clip-path="url(#yj-tree-clip)"/>
    <clipPath id="yj-tree-clip"><path d="${geometry.squares
      .map((i) => {
        const p = centerOf(i);
        return `M${p.x - CELL / 2} ${p.y - CELL / 2}h${CELL}v${CELL}h${-CELL}Z`;
      })
      .join('')}"/></clipPath>
    <g class="grid">${geometry.squares
      .map((i) => {
        const p = centerOf(i);
        return `<rect x="${p.x - CELL / 2}" y="${p.y - CELL / 2}" width="${CELL}" height="${CELL}"/>`;
      })
      .join('')}</g>
    <g class="ledges">${ledges}</g>
    <path class="lips" d="${lips}"/>
    ${star}
    <g class="coords" aria-hidden="true">${coords}</g>`;

  const under = el('g', { class: 'layer-under' });
  const pieces = el('g', { class: 'layer-pieces' });
  const over = el('g', { class: 'layer-over' });
  const fx = el('g', { class: 'layer-fx' });
  svg.append(tree, under, pieces, over, fx);

  const translate = (p: { x: number; y: number }) => `translate(${p.x}px, ${p.y}px)`;

  function ghost(kind: Kind, owner: Player, at: { x: number; y: number }): SVGGElement {
    const g = el('g', { class: 'ghost' });
    g.style.transform = translate(at);
    g.innerHTML = spriteUse(kind, owner);
    fx.append(g);
    return g;
  }

  function fade(node: Element, frames: Keyframe[], options: KeyframeAnimationOptions): void {
    if (typeof node.animate !== 'function') {
      node.remove();
      return;
    }
    const animation = node.animate(frames, { fill: 'both', ...options });
    animation.onfinish = () => node.remove();
    animation.oncancel = () => node.remove();
  }

  function setState(next: GameState, events?: readonly GameEvent[]): void {
    fx.textContent = '';
    let html = '';
    for (const i of geometry.squares) {
      const cell = next.board[i];
      if (cell === null) continue;
      const p = centerOf(i);
      html += `<g class="piece ${cell.kind} ${cell.owner}" data-sq="${i}" style="transform:${translate(p)}"><g class="sprite">${spriteUse(cell.kind, cell.owner)}</g></g>`;
    }
    pieces.innerHTML = html;
    if (!events || events.length === 0 || reducedMotion()) return;

    const nodeAt = (i: number) => pieces.querySelector<SVGGElement>(`[data-sq="${i}"]`);
    const placed = events.find((e) => e.type === 'placed');
    const origin = placed && placed.type === 'placed' ? placed.at : -1;
    const delay = origin >= 0 ? 90 : 0;
    const away = (from: number) => {
      const r = rowOf(from, size);
      const c = colOf(from, size);
      if (origin < 0) return center(r, c);
      const dr = Math.sign(r - rowOf(origin, size));
      const dc = Math.sign(c - colOf(origin, size));
      return center(r + dr * 0.9, c + dc * 0.9);
    };
    const same = (a: Piece | null, b: Piece) => a !== null && a.owner === b.owner && a.kind === b.kind;

    for (const event of events) {
      switch (event.type) {
        case 'hung': {
          const sprite = nodeAt(event.at)?.querySelector('.sprite');
          sprite?.animate(
            [
              { transform: 'translateY(-26px)', opacity: 0 },
              { transform: 'translateY(0)', opacity: 1 },
            ],
            { duration: 260, easing: 'cubic-bezier(.2,.9,.3,1.2)' },
          );
          break;
        }
        case 'placed': {
          const sprite = nodeAt(event.at)?.querySelector('.sprite');
          if (sprite && same(next.board[event.at], { owner: event.player, kind: event.kind })) {
            sprite.animate(
              [
                { transform: 'scale(.35)', opacity: 0 },
                { transform: 'scale(1.08)', opacity: 1, offset: 0.7 },
                { transform: 'scale(1)', opacity: 1 },
              ],
              { duration: 200, easing: 'ease-out' },
            );
          } else {
            // Placed and taken off again in the same move (built at once).
            fade(ghost(event.kind, event.player, centerOf(event.at)), [{ opacity: 0.9 }, { opacity: 0 }], {
              duration: 320,
              delay: 120,
            });
          }
          break;
        }
        case 'pushed': {
          const node = nodeAt(event.to);
          if (node && same(next.board[event.to], event.piece)) {
            node.animate([{ transform: translate(centerOf(event.from)) }, { transform: translate(centerOf(event.to)) }], {
              duration: 240,
              delay,
              easing: 'cubic-bezier(.2,.8,.3,1)',
              fill: 'backwards',
            });
          }
          break;
        }
        case 'fellOff': {
          const from = centerOf(event.from);
          fade(
            ghost(event.piece.kind, event.piece.owner, from),
            [
              { transform: translate(from), opacity: 1 },
              { transform: `${translate(away(event.from))} scale(.7)`, opacity: 0 },
            ],
            { duration: 380, delay, easing: 'ease-in' },
          );
          break;
        }
        case 'captured': {
          const from = centerOf(event.from);
          const owner: Player = event.player === 'frost' ? 'holly' : 'frost';
          fade(
            ghost('bell', owner, from),
            [
              { transform: translate(from), opacity: 1 },
              { transform: `${translate(away(event.from))} rotate(25deg) scale(.7)`, opacity: 0 },
            ],
            { duration: 420, delay, easing: 'ease-in' },
          );
          break;
        }
        case 'scooped': {
          const from = centerOf(event.from);
          const at = centerOf(event.at);
          fade(
            ghost('snowman', event.snowman.owner, from),
            [
              { transform: translate(from), opacity: 1 },
              { transform: translate(at), opacity: 1, offset: 0.5 },
              { transform: `${translate(at)} scale(.5)`, opacity: 0 },
            ],
            { duration: 480, delay, easing: 'ease-in-out' },
          );
          fade(
            ghost('bell', event.bell.owner, at),
            [
              { transform: translate(at), opacity: 1 },
              { transform: translate(at), opacity: 1, offset: 0.5 },
              { transform: `${translate(at)} scale(.5)`, opacity: 0 },
            ],
            { duration: 480, delay, easing: 'ease-in-out' },
          );
          break;
        }
        case 'built':
        case 'gathered': {
          const squares = event.type === 'built' ? event.line : [event.from];
          for (const i of squares) {
            const p = centerOf(i);
            const ring = el('circle', { class: 'fx-ring', r: '40' });
            ring.style.transform = translate(p);
            fx.append(ring);
            fade(
              ring,
              [
                { transform: `${translate(p)} scale(.6)`, opacity: 0.9 },
                { transform: `${translate(p)} scale(1.25)`, opacity: 0 },
              ],
              { duration: 520, delay: delay + 160, easing: 'ease-out' },
            );
            fade(
              ghost('snowman', event.player, p),
              [
                { transform: translate(p), opacity: 0.95 },
                { transform: `translate(${p.x}px, ${p.y - 34}px) scale(.8)`, opacity: 0 },
              ],
              { duration: 560, delay: delay + 160, easing: 'ease-out' },
            );
          }
          break;
        }
        default:
          break;
      }
    }
  }

  function setOverlay(underMarkup: string, overMarkup: string): void {
    under.innerHTML = underMarkup;
    over.innerHTML = overMarkup;
  }

  function squareAt(clientX: number, clientY: number): number | null {
    const matrix = svg.getScreenCTM();
    if (!matrix) return null;
    const p = new DOMPoint(clientX, clientY).matrixTransform(matrix.inverse());
    const col = Math.floor((p.x - MARGIN) / CELL);
    const row = size - 1 - Math.floor((p.y - MARGIN) / CELL);
    if (levelAt(row, col) === 0) return null;
    return row * size + col;
  }

  setState(state);
  return { svg, setState, setOverlay, squareAt, center, geometry };
}

// --- Overlay markup helpers ------------------------------------------------

export function overlayHelpers(view: Pick<BoardView, 'center' | 'geometry'>) {
  const { size } = view.geometry;
  const at = (i: number) => view.center(rowOf(i, size), colOf(i, size));
  return {
    at,
    square(i: number, cls: string): string {
      const p = at(i);
      return `<rect class="${cls}" x="${p.x - CELL / 2 + 5}" y="${p.y - CELL / 2 + 5}" width="${CELL - 10}" height="${CELL - 10}" rx="12"/>`;
    },
    ring(i: number, cls: string, r = 42): string {
      const p = at(i);
      return `<circle class="${cls}" cx="${p.x}" cy="${p.y}" r="${r}"/>`;
    },
    /** A rounded band along a row of squares. */
    band(line: readonly number[], cls: string): string {
      const ends = [...line].sort((a, b) => a - b);
      const a = at(ends[0]);
      const b = at(ends[ends.length - 1]);
      return `<line class="${cls}" x1="${a.x}" y1="${a.y}" x2="${b.x}" y2="${b.y}"/>`;
    },
    /** A rounded outline around a row of squares, for drawing over the pieces. */
    outline(line: readonly number[], cls: string, half = 44): string {
      const ends = [...line].sort((a, b) => a - b);
      const a = at(ends[0]);
      const b = at(ends[ends.length - 1]);
      const len = Math.hypot(b.x - a.x, b.y - a.y) || 1;
      const nx = (-(b.y - a.y) / len) * half;
      const ny = ((b.x - a.x) / len) * half;
      const f = (n: number) => n.toFixed(1);
      return `<path class="${cls}" d="M${f(a.x + nx)} ${f(a.y + ny)}L${f(b.x + nx)} ${f(b.y + ny)}A${half} ${half} 0 0 0 ${f(b.x - nx)} ${f(b.y - ny)}L${f(a.x - nx)} ${f(a.y - ny)}A${half} ${half} 0 0 0 ${f(a.x + nx)} ${f(a.y + ny)}Z"/>`;
    },
    sprite(kind: Kind, owner: Player, i: number, cls: string, scale = 1): string {
      const p = at(i);
      return `<g class="${cls}" transform="translate(${p.x} ${p.y}) scale(${scale})">${spriteUse(kind, owner)}</g>`;
    },
    /** An arrow from the centre of `from` towards the point `to` (a square centre or a spot off the tree). */
    arrow(from: number, to: { x: number; y: number }, cls: string, marker: string): string {
      const a = at(from);
      const dx = to.x - a.x;
      const dy = to.y - a.y;
      const len = Math.hypot(dx, dy) || 1;
      const ux = dx / len;
      const uy = dy / len;
      const x1 = a.x + ux * 20;
      const y1 = a.y + uy * 20;
      const x2 = to.x - ux * 30;
      const y2 = to.y - uy * 30;
      return `<line class="${cls}" x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" marker-end="url(#${marker})"/>`;
    },
    /** Where a piece on `from`, pushed away from `origin`, would land (possibly off the tree). */
    beyond(from: number, origin: number): { x: number; y: number } {
      const r = rowOf(from, size);
      const c = colOf(from, size);
      const dr = Math.sign(r - rowOf(origin, size));
      const dc = Math.sign(c - colOf(origin, size));
      return view.center(r + dr * 0.95, c + dc * 0.95);
    },
  };
}
