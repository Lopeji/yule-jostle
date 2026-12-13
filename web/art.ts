/**
 * Inline SVG art: piece sprites as <symbol>s in one shared <defs> block, plus
 * small helpers to draw them on the board or as icons in the side panel.
 * Every sprite is drawn in a 100×100 box centred on the origin.
 */
import type { Kind, Player } from '../src/index.ts';

const SVG_NS = 'http://www.w3.org/2000/svg';

interface Palette {
  light: string;
  mid: string;
  deep: string;
  ink: string;
}

export const COLORS: Record<Player, Palette> = {
  frost: { light: '#bfe4ff', mid: '#4aa3ef', deep: '#1f5f9e', ink: '#0b2a4a' },
  holly: { light: '#ffc2c4', mid: '#e0444b', deep: '#9e1b24', ink: '#ffffff' },
};

const GOLD = '#ffd166';
const GOLD_DEEP = '#8a5d0a';
const LEAF = '#2f8f55';
const LEAF_DEEP = '#1b5e36';
const SHADOW = '<ellipse cx="3" cy="{y}" rx="{rx}" ry="6" fill="#020814" opacity=".38"/>';

function shadow(y: number, rx: number): string {
  return SHADOW.replace('{y}', String(y)).replace('{rx}', String(rx));
}

function snowball(owner: Player): string {
  const c = COLORS[owner];
  const mark =
    owner === 'frost'
      ? // a little six-armed snowflake
        `<g transform="translate(9 9)" stroke="${c.deep}" stroke-width="3.4" stroke-linecap="round" fill="none">
           <path d="M0 -9.5V9.5M-8.2 -4.75L8.2 4.75M-8.2 4.75L8.2 -4.75"/>
         </g>`
      : // a sprig of holly: two leaves and two berries
        `<g transform="translate(8 7)">
           <path d="M0 0C3 -7 11 -10 18 -8C15 -4 13 2 7 4C4 4 1 2 0 0Z" fill="${LEAF}" stroke="${LEAF_DEEP}" stroke-width="1.2"/>
           <path d="M0 0C-3 -7 -11 -10 -18 -8C-15 -4 -13 2 -7 4C-4 4 -1 2 0 0Z" fill="${LEAF}" stroke="${LEAF_DEEP}" stroke-width="1.2"/>
           <circle cx="-3.5" cy="2.5" r="4.8" fill="#d8232e" stroke="#7c0f16" stroke-width="1.2"/>
           <circle cx="4" cy="3.5" r="4.8" fill="#ec3a44" stroke="#7c0f16" stroke-width="1.2"/>
         </g>`;
  return `${shadow(31, 27)}
    <circle r="31" fill="url(#yj-g-ball-${owner})" stroke="${c.deep}" stroke-width="4.5"/>
    <ellipse cx="-11" cy="-13" rx="9" ry="5.5" fill="#fff" opacity=".9" transform="rotate(-35 -11 -13)"/>
    ${mark}`;
}

function snowman(owner: Player): string {
  const c = COLORS[owner];
  const hat =
    owner === 'frost'
      ? // a top hat with a pale band
        `<rect x="-17" y="-30" width="34" height="5.5" rx="2.7" fill="#123a66"/>
         <rect x="-11" y="-47" width="22" height="19" rx="2" fill="${c.deep}" stroke="#123a66" stroke-width="1.5"/>
         <rect x="-11" y="-34.5" width="22" height="4.5" fill="${c.light}"/>`
      : // a bobble hat with a white trim
        `<path d="M-15 -26C-14 -40 -4 -47 6 -45C12 -44 17 -39 14 -33L15 -26Z" fill="#d8343c" stroke="${c.deep}" stroke-width="1.5"/>
         <rect x="-17" y="-30" width="34" height="7" rx="3.5" fill="#f4f7fb" stroke="#c9d6e4" stroke-width="1"/>
         <circle cx="14" cy="-42" r="5.8" fill="#f4f7fb" stroke="#c9d6e4" stroke-width="1"/>`;
  return `${shadow(38, 25)}
    <circle cy="17" r="22" fill="url(#yj-g-man)" stroke="${c.deep}" stroke-width="4"/>
    <circle cy="13" r="2.6" fill="#1b2433"/>
    <circle cy="24" r="2.6" fill="#1b2433"/>
    <circle cy="-13" r="15" fill="url(#yj-g-man)" stroke="${c.deep}" stroke-width="4"/>
    <path d="M-14 -1Q0 7 14 -1L14 5Q0 13 -14 5Z" fill="${c.mid}" stroke="${c.deep}" stroke-width="1.5"/>
    <path d="M5 4L11 19L5 21L0 6Z" fill="${c.mid}" stroke="${c.deep}" stroke-width="1.5" stroke-linejoin="round"/>
    <circle cx="-5" cy="-16" r="2.3" fill="#1b2433"/>
    <circle cx="5" cy="-16" r="2.3" fill="#1b2433"/>
    <path d="M0 -12L11 -9.5L0 -7Z" fill="#ff8a2a" stroke="#c45a10" stroke-width="1" stroke-linejoin="round"/>
    ${hat}`;
}

function bell(owner: Player): string {
  const c = COLORS[owner];
  return `${shadow(36, 24)}
    <circle cy="-31" r="6" fill="none" stroke="${GOLD}" stroke-width="4"/>
    <path d="M-23 19C-23 -2 -19 -24 0 -25C19 -24 23 -2 23 19C27 21 31 23 31 27L-31 27C-31 23 -27 21 -23 19Z"
      fill="${c.mid}" stroke="${c.deep}" stroke-width="3.5" stroke-linejoin="round"/>
    <path d="M-12 15C-13 1 -10 -11 -3 -17" fill="none" stroke="#fff" stroke-opacity=".6" stroke-width="4" stroke-linecap="round"/>
    <circle cy="32" r="6" fill="${GOLD}" stroke="${GOLD_DEEP}" stroke-width="2"/>
    <path d="M0 -24L-13 -32L-13 -17ZM0 -24L13 -32L13 -17Z" fill="${LEAF}" stroke="${LEAF_DEEP}" stroke-width="1.5" stroke-linejoin="round"/>
    <circle cy="-24" r="3.6" fill="${LEAF}" stroke="${LEAF_DEEP}" stroke-width="1.2"/>`;
}

/** A five-pointed star path centred on the origin. */
export function starPath(outer: number, inner: number): string {
  const points: string[] = [];
  for (let k = 0; k < 10; k++) {
    const r = k % 2 === 0 ? outer : inner;
    const a = -Math.PI / 2 + (k * Math.PI) / 5;
    points.push(`${(r * Math.cos(a)).toFixed(2)} ${(r * Math.sin(a)).toFixed(2)}`);
  }
  return `M${points.join('L')}Z`;
}

function defsMarkup(): string {
  const symbol = (id: string, body: string) => `<symbol id="${id}" viewBox="-50 -50 100 100" overflow="visible">${body}</symbol>`;
  const ballGradient = (owner: Player, edge: string, mid: string) =>
    `<radialGradient id="yj-g-ball-${owner}" cx="38%" cy="32%" r="72%">
       <stop offset="0" stop-color="#ffffff"/><stop offset=".55" stop-color="${mid}"/><stop offset="1" stop-color="${edge}"/>
     </radialGradient>`;
  const arrow = (id: string, fill: string) =>
    `<marker id="${id}" viewBox="0 0 10 10" refX="6" refY="5" markerWidth="3.6" markerHeight="3.6" orient="auto-start-reverse">
       <path d="M0 0L10 5L0 10Z" fill="${fill}"/>
     </marker>`;
  return `<defs>
    ${ballGradient('frost', '#93c8f3', '#e4f3ff')}
    ${ballGradient('holly', '#f0a3a7', '#fff0f0')}
    <radialGradient id="yj-g-man" cx="38%" cy="32%" r="72%">
      <stop offset="0" stop-color="#ffffff"/><stop offset=".6" stop-color="#eef4fa"/><stop offset="1" stop-color="#c2d3e6"/>
    </radialGradient>
    <radialGradient id="yj-g-star" cx="50%" cy="45%" r="60%">
      <stop offset="0" stop-color="#fff3c4"/><stop offset=".6" stop-color="${GOLD}"/><stop offset="1" stop-color="#e0a52a"/>
    </radialGradient>
    <radialGradient id="yj-g-glow" cx="50%" cy="50%" r="50%">
      <stop offset="0" stop-color="${GOLD}" stop-opacity=".55"/><stop offset="1" stop-color="${GOLD}" stop-opacity="0"/>
    </radialGradient>
    <pattern id="yj-needles" width="24" height="24" patternUnits="userSpaceOnUse">
      <path d="M3 6l5 -4M12 15l5 -4M19 4l3 3M6 19l3 3" stroke="#04140d" stroke-opacity=".28" stroke-width="2" stroke-linecap="round"/>
      <circle cx="16" cy="21" r="1.2" fill="#eaf4ff" fill-opacity=".22"/>
      <circle cx="8" cy="11" r="1" fill="#eaf4ff" fill-opacity=".18"/>
    </pattern>
    ${arrow('yj-arrow-push', GOLD)}
    ${arrow('yj-arrow-off', '#ff9b8f')}
    ${(['frost', 'holly'] as const)
      .map((p) => symbol(`yj-snowball-${p}`, snowball(p)) + symbol(`yj-snowman-${p}`, snowman(p)) + symbol(`yj-bell-${p}`, bell(p)))
      .join('')}
  </defs>`;
}

/** Put the shared sprites and gradients into the page once. */
export function installArt(): void {
  if (document.getElementById('yj-art')) return;
  const svg = document.createElementNS(SVG_NS, 'svg');
  svg.id = 'yj-art';
  svg.setAttribute('width', '0');
  svg.setAttribute('height', '0');
  svg.setAttribute('aria-hidden', 'true');
  svg.setAttribute('focusable', 'false');
  svg.style.position = 'absolute';
  svg.style.width = '0';
  svg.style.height = '0';
  svg.style.overflow = 'hidden';
  svg.innerHTML = defsMarkup();
  document.body.prepend(svg);
}

/** A sprite placed with its centre at the current origin. */
export function spriteUse(kind: Kind, owner: Player): string {
  return `<use href="#yj-${kind}-${owner}" x="-50" y="-50" width="100" height="100"/>`;
}

/** A standalone inline icon for HTML. */
export function icon(kind: Kind, owner: Player, size = 28, extraClass = ''): string {
  return `<svg class="icon ${extraClass}" viewBox="-50 -50 100 100" width="${size}" height="${size}" aria-hidden="true" focusable="false">${spriteUse(kind, owner)}</svg>`;
}
