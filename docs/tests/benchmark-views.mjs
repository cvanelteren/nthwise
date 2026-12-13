// Exercise the compiled script. Dev mode and reduced motion hid a missing
// D3 transition method that left the speedup bars at zero width on Pages.
import assert from 'node:assert/strict';
import { preview } from 'astro';
import { chromium } from 'playwright-core';

const server = process.env.BENCH_SITE ? null : await preview({
  server: { host: '127.0.0.1', port: 4317 }, logLevel: 'silent',
});
const site = process.env.BENCH_SITE || `http://127.0.0.1:${server.port}/nthwise/`;
const views = { dit: 9, syntropy: 13, runtime: 22 };
let browser;
try {
  browser = await chromium.launch(process.env.CHROME_BIN
    ? { executablePath: process.env.CHROME_BIN } : { channel: 'chrome' });
  for (const width of [1280, 390]) {
    for (const reducedMotion of ['no-preference', 'reduce']) {
      const page = await browser.newPage({ viewport: { width, height: 900 }, reducedMotion });
      page.setDefaultTimeout(10000);
      const errors = [];
      page.on('pageerror', (error) => errors.push(error.message));
      await page.route('https://fonts.**', (route) => route.abort());
      await page.goto(site + '#speedups');
      await page.locator('#d3-stage svg').waitFor();
      for (const mode of ['syntropy', 'runtime', 'dit']) {
        await page.locator(`[data-mode="${mode}"]`).click();
        const stage = page.locator('#d3-stage');
        await stage.evaluate((el) => Promise.all(el.getAnimations({ subtree: true }).map(a => a.finished)));
        assert.deepEqual(errors, []);
        assert.equal(await stage.locator('.task').count(), views[mode]);
        assert.equal(await stage.locator('.task text tspan:first-child').count(), views[mode]);
        const marks = stage.locator(mode === 'runtime' ? '.task rect[width="10"], .task path' : '.speed-bar');
        assert.equal(await marks.count(), views[mode] * (mode === 'runtime' ? 2 : 1));
        assert.ok(await marks.evaluateAll(nodes => nodes.every(node => {
          const box = node.getBoundingClientRect();
          return box.width > 0 && box.height > 0;
        })));
        assert.equal(await stage.locator('math msub').count(), mode === 'dit' ? 6 : mode === 'syntropy' ? 2 : 8);
        assert.equal(new URL(page.url()).searchParams.get('view'), mode);
        await page.reload();
        await page.locator('#d3-stage svg').waitFor();
        assert.equal(await page.locator('.d3-tab[aria-pressed=true]').getAttribute('data-mode'), mode);
        assert.equal(await stage.locator('.task').count(), views[mode]);
      }
      assert.deepEqual(errors, []);
      await page.close();
      console.log(`All benchmark views passed at ${width}px, motion preference ${reducedMotion}`);
    }
  }
} finally {
  await browser?.close();
  await server?.stop();
}
