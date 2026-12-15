// Exercise the compiled script. Dev mode and reduced motion hid a missing
// D3 transition method that left the speedup bars at zero width on Pages.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { preview } from 'astro';
import { csvParse } from 'd3';
import { chromium } from 'playwright-core';

const read = (file) => readFileSync(new URL(file, import.meta.url), 'utf8');
const results = (file) => JSON.parse(read('../../benchmarks/' + file + '.json'));
const candidate = results('revisions/suite');
const published = results('revisions/pypi/suite').labels.at(-1) === 'v' + results('results').nthwise;
const source = published ? 'revisions/pypi/' : 'revisions/';
const releases = results(source + 'releases');
const pid = results(source + 'pid');
const suite = results(source + 'suite');
const runs = published ? suite.runs : [];
const gpu = csvParse(read('../public/benchmarks/sample-entropy.csv'));

// Sum the per-task medians directly from the raw rounds. The pooled result
// is independent of the order in which the three runs appear in the file.
function totals({ samples }, start, count) {
  const rows = Object.entries(samples).filter(([name]) => !name.startsWith('Extra /'));
  assert.equal(rows.length, 21);
  return [2, 3].map(i => {
    let ms = 0;
    for (const [, values] of rows) {
      const sorted = values.slice(start, start + count).map(row => row[i]).sort((a, b) => a - b);
      assert.equal(sorted.length, count);
      ms += (sorted[count / 2 - 1] + sorted[count / 2]) / 2;
    }
    return ms.toFixed(1) + ' ms';
  });
}

async function checkTimings(page) {
  const series = JSON.parse(await page.locator('#d3-bench').getAttribute('data-bench'));
  for (const [name, data] of [['dit', results('results_dit')], ['syntropy', results('results')]]) {
    assert.equal(data.nthwise, releases.versions[1]);
    const recorded = data.rows.sort((a, b) => b.speedup - a.speedup);
    assert.deepEqual(series[name].map(row => [row.rustMs, row.pythonMs]),
      recorded.map(row => [row.rust_ms, row.python_ms]));
  }
  const section = page.locator('#release-benchmarks');
  const summary = await section.locator('.prose-measure p').textContent();
  assert.ok(summary.includes(published ? 'both PyPI wheels' : 'local release build'));
  for (const ms of totals(suite, 0, suite.rounds)) assert.ok(summary.includes(ms));
  const table = section.locator('#release-times');
  assert.deepEqual(await table.locator('thead th').allTextContents(),
    ['Task', ...releases.versions.map(v => 'v' + v), 'Speedup']);
  const mmi = pid.tasks.find(t => t.name.startsWith('PID I_mmi'));
  const speedup = (mmi.ms[0] / mmi.ms[1]).toLocaleString('en-US', { maximumSignificantDigits: 3 });
  assert.equal(await table.locator('tbody tr').nth(2).locator('td').last().textContent(), speedup + '×');
  for (const summary of await section.locator('summary').all()) await summary.click();
  assert.equal(await section.locator('#pid-benchmarks tbody tr').count(), pid.tasks.length);
  const allTasks = await section.locator('.history tbody tr').first().locator('td').allTextContents();
  assert.deepEqual(allTasks.slice(-2), totals(suite, 0, suite.rounds));
  const lines = await section.locator('#suite-runs tbody tr').all();
  assert.equal(lines.length, 1 + runs.length);
  let start = 0;
  for (const [j, line] of lines.entries()) {
    const actual = (await line.locator('td').allTextContents()).slice(0, 2);
    if (j === 0) {
      assert.deepEqual(actual, totals(candidate, 0, candidate.rounds));
    } else {
      const { rounds } = runs[j - 1];
      assert.deepEqual(actual, totals(suite, start, rounds));
      start += rounds;
    }
  }
  assert.equal(start, published ? suite.rounds : 0);
  assert.ok(await section.locator('table').evaluateAll(tables => tables.every(table =>
    table.getBoundingClientRect().right <= document.documentElement.clientWidth &&
    [...table.querySelectorAll('td, th:not(:first-child)')].every(cell => cell.scrollWidth <= cell.clientWidth + 1)
  )));
  const text = (await page.locator('#gpu-sample-entropy').textContent()).replace(/\s+/g, ' ');
  const signal = gpu.find(r => r.timing === 'warm' && r.samples === '100000');
  for (const time of [signal.rtx_ms, signal.cpu_ms, signal.radeon_ms]) {
    assert.ok(text.includes(Number(time).toFixed(1) + ' ms'));
  }
  const batch = gpu.find(r => r.timing === 'session' && r.samples === '100000' && r.signals === '64');
  for (const time of [batch.rtx_ms, batch.cpu_ms]) assert.ok(text.includes((time / 1000).toFixed(2) + ' s'));
  for (const samples of ['20000', '100000']) {
    const first = gpu.find(r => r.timing === 'session' && r.samples === samples && +r.rtx_ms < +r.cpu_ms);
    if (first) assert.ok(text.includes(first.signals + ' signals of ' + Number(samples).toLocaleString('en-US')));
  }
}

const server = process.env.BENCH_SITE ? null : await preview({
  server: { host: '127.0.0.1', port: 4317 }, logLevel: 'silent',
});
const base = process.env.READTHEDOCS_CANONICAL_URL
  ? new URL(process.env.READTHEDOCS_CANONICAL_URL).pathname.replace(/\/?$/, '/')
  : '/nthwise/';
const site = process.env.BENCH_SITE || `http://127.0.0.1:${server.port}${base}`;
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
      await checkTimings(page);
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
