// Files the web build embeds (see the loaders in scripts/web.ts).
declare module '*.ynet' {
  /** A trained network, as written by train/yule/export.py. */
  const bytes: Uint8Array;
  export default bytes;
}
