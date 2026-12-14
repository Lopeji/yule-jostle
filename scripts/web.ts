/**
 * The browser game.
 *
 *   node scripts/web.ts [--port 5173]   serve it, rebuilt on every page load
 *   node scripts/web.ts --build         write dist/web/index.html
 *
 * Everything is bundled into one self-contained HTML file: web/index.html with
 * web/style.css and the bundled web/app.ts inlined. The search runs in a Web
 * Worker built from web/engine-worker.ts, whose source is embedded in the app
 * as the string __WORKER_SOURCE__ and started from a blob: URL.
 */
import { createServer } from 'node:http';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { build } from 'esbuild';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const web = join(root, 'web');

async function bundle(entry: string, define: Record<string, string> = {}): Promise<string> {
  const result = await build({
    entryPoints: [join(web, entry)],
    bundle: true,
    format: 'iife',
    target: 'es2022',
    minify: true,
    write: false,
    define,
    // The trained network (models/*.ynet), embedded in the worker as bytes.
    loader: { '.ynet': 'binary' },
    logLevel: 'silent',
  });
  return result.outputFiles[0].text;
}

/** Keep inlined code from closing its <script> or <style> element early. */
function safeInline(code: string, tag: 'script' | 'style'): string {
  return code.replace(new RegExp(`</${tag}`, 'gi'), `<\\/${tag}`);
}

/** The engine worker's script, with the trained network embedded. */
export function buildWorker(): Promise<string> {
  return bundle('engine-worker.ts');
}

export async function buildPage(): Promise<string> {
  const worker = await buildWorker();
  const app = await bundle('app.ts', { __WORKER_SOURCE__: JSON.stringify(worker) });
  const css = readFileSync(join(web, 'style.css'), 'utf8');
  const html = readFileSync(join(web, 'index.html'), 'utf8');
  const styleTag = '<link rel="stylesheet" href="style.css">';
  const scriptTag = '<script src="app.js"></script>';
  if (!html.includes(styleTag) || !html.includes(scriptTag)) {
    throw new Error(`web/index.html must contain ${styleTag} and ${scriptTag}`);
  }
  // Function replacements, so `$&` and friends in the code aren't treated as patterns.
  return html
    .replace(styleTag, () => `<style>\n${safeInline(css, 'style')}\n</style>`)
    .replace(scriptTag, () => `<script>\n${safeInline(app, 'script')}\n</script>`);
}

function errorPage(error: unknown): string {
  const text = String(error instanceof Error ? (error.stack ?? error.message) : error);
  const escaped = text.replace(/[&<>]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' })[c] ?? c);
  return `<!DOCTYPE html><meta charset="utf-8"><title>Build failed</title><pre style="white-space:pre-wrap">${escaped}</pre>`;
}

const samePath = (a: string, b: string) => (process.platform === 'win32' ? a.toLowerCase() === b.toLowerCase() : a === b);
const isMain = process.argv[1] !== undefined && samePath(resolve(process.argv[1]), fileURLToPath(import.meta.url));

if (isMain) {
  const { values } = parseArgs({ options: { build: { type: 'boolean' }, port: { type: 'string', default: '5173' } } });
  if (values.build) {
    const out = join(root, 'dist', 'web', 'index.html');
    mkdirSync(dirname(out), { recursive: true });
    const page = await buildPage();
    writeFileSync(out, page);
    console.log(`Wrote ${out} (${(page.length / 1024).toFixed(0)} KB)`);
  } else {
    const port = Number(values.port);
    createServer(async (req, res) => {
      if (req.url !== '/' && req.url !== '/index.html') {
        res.writeHead(404).end();
        return;
      }
      let page: string;
      let status = 200;
      try {
        page = await buildPage();
      } catch (error) {
        status = 500;
        page = errorPage(error);
        console.error(error);
      }
      res.writeHead(status, { 'content-type': 'text/html; charset=utf-8', 'cache-control': 'no-store' }).end(page);
    }).listen(port, '127.0.0.1', () => {
      console.log(`Yule Jostle: http://localhost:${port}  (rebuilt on every page load; Ctrl+C to stop)`);
    });
  }
}
