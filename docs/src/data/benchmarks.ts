import { quantile } from 'd3';
import dit from '../../../benchmarks/results_dit.json';
import syntropy from '../../../benchmarks/results.json';

export interface BenchRow {
  baseline: 'dit' | 'syntropy';
  group: string;
  name: string;
  rustMs: number;
  pythonMs: number;
  speedup: number;
  maxDiff: number;
  rustRange: string;
  pythonRange: string;
}

const middleHalf = (times: number[]) =>
  [0.25, 0.75].map((p) => Number(quantile(times, p)!.toPrecision(3))).join('–');

// Read the recorded runs at build time. Only the summaries go to the browser.
function rows(source: typeof dit, baseline: BenchRow['baseline']): BenchRow[] {
  return source.rows.map((row) => ({
    baseline,
    group: baseline === 'dit'
      ? (row.name.startsWith('PID ') ? 'PID' : 'Multivariate')
      : row.group,
    name: row.name.replace('->', ' → ').replace(' x ', ' × '),
    rustMs: row.rust_ms,
    pythonMs: row.python_ms,
    speedup: row.speedup,
    maxDiff: row.max_diff,
    rustRange: middleHalf(row.nthwise_rounds_ms),
    pythonRange: middleHalf(row.baseline_rounds_ms),
  })).sort((a, b) => b.speedup - a.speedup);
}

export const BENCH_DIT = rows(dit, 'dit');
export const BENCH_SYNTROPY = rows(syntropy, 'syntropy');

function medianSpeedup(sorted: BenchRow[]) {
  const mid = Math.floor(sorted.length / 2);
  return ((sorted[mid].speedup + sorted[sorted.length - 1 - mid].speedup) / 2).toFixed(1);
}

const all = [...BENCH_DIT, ...BENCH_SYNTROPY];
export const cpuRun = {
  date: dit.date === syntropy.date ? dit.date : [dit.date, syntropy.date].sort().join(' – '),
  version: dit.nthwise,
  cpu: dit.cpu.replace(' with Radeon Graphics', ''),
  threads: dit.rayon_threads,
  rounds: dit.rounds,
  ditVersion: dit.baseline_version,
  syntropyRevision: syntropy.baseline_version,
  ditMedian: medianSpeedup(BENCH_DIT),
  syntropyMedian: medianSpeedup(BENCH_SYNTROPY),
  maxDiff: Math.max(...all.map((row) => row.maxDiff)).toExponential(2),
};
