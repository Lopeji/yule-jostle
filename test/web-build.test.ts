import assert from 'node:assert/strict';
import { test } from 'node:test';
import { buildPage } from '../scripts/web.ts';

test('the browser game builds into one self-contained page', async () => {
  const page = await buildPage();
  assert.match(page, /^<!DOCTYPE html>/i);
  assert.match(page, /<title>Yule Jostle<\/title>/);
  assert.match(page, /<meta name="claude:search" content="[^"]{40,600}">/);
  // Everything is inlined: no local scripts or stylesheets left to load.
  assert.doesNotMatch(page, /<script[^>]*\ssrc=/i);
  for (const [link] of page.matchAll(/<link[^>]*rel="stylesheet"[^>]*>/gi)) {
    assert.match(link, /href="https:\/\/fonts\.googleapis\.com\//, `unexpected stylesheet ${link}`);
  }
  assert.ok(page.length < 1_000_000, 'page is unexpectedly large');
});
