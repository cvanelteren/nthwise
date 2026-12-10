export interface BenchRow {
  baseline: 'dit' | 'syntropy';
  group: string;
  name: string;
  rustMs: number;
  pythonMs: number;
  speedup: number;
  maxDiff: number;
}

export const BENCH_DIT: BenchRow[] = [
  { baseline: 'dit', group: 'PID', name: 'PID I_pm (3 → 1, 18 atoms)', rustMs: 0.2271, pythonMs: 111.2769, speedup: 490.09, maxDiff: 2.14e-16 },
  { baseline: 'dit', group: 'Multivariate / IPF', name: 'Connected Info (4 vars, IPF)', rustMs: 0.0505, pythonMs: 16.558, speedup: 327.91, maxDiff: 8.95e-8 },
  { baseline: 'dit', group: 'PID', name: 'PID I_dep (3 vars, IPF)', rustMs: 0.0424, pythonMs: 13.2822, speedup: 313.3, maxDiff: 5.75e-8 },
  { baseline: 'dit', group: 'PID', name: 'PID I_sx (3 → 1, 18 atoms)', rustMs: 0.2567, pythonMs: 62.3341, speedup: 242.86, maxDiff: 3.40e-16 },
  { baseline: 'dit', group: 'PID', name: 'PID I_min (3 → 1, 18 atoms)', rustMs: 0.109, pythonMs: 7.1974, speedup: 66.06, maxDiff: 1.39e-17 },
  { baseline: 'dit', group: 'PID', name: 'PID I_min (4 → 1, 166 atoms)', rustMs: 2.4927, pythonMs: 139.8143, speedup: 56.09, maxDiff: 5.55e-17 },
  { baseline: 'dit', group: 'PID', name: 'PID I_mmi (4 → 1, 166 atoms)', rustMs: 2.8981, pythonMs: 147.5691, speedup: 50.92, maxDiff: 1.67e-16 },
  { baseline: 'dit', group: 'Multivariate / IPF', name: 'O-Information (6 vars)', rustMs: 0.1465, pythonMs: 5.4076, speedup: 36.9, maxDiff: 0.0 },
  { baseline: 'dit', group: 'Multivariate / IPF', name: 'TSE Complexity (6 vars)', rustMs: 0.3153, pythonMs: 10.2523, speedup: 32.51, maxDiff: 7.77e-16 },
];

export const BENCH_SYNTROPY: BenchRow[] = [
  { baseline: 'syntropy', group: 'Gaussian', name: 'Simulated Annealing (8 vars)', rustMs: 0.096, pythonMs: 29.8777, speedup: 311.35, maxDiff: 0.0 },
  { baseline: 'syntropy', group: 'Discrete', name: 'PhiID i_sx (4 vars, 16 atoms)', rustMs: 0.2415, pythonMs: 12.9812, speedup: 53.75, maxDiff: 3.67e-16 },
  { baseline: 'syntropy', group: 'Gaussian', name: 'O-Info Rate (3 x 500k CSD)', rustMs: 24.3675, pythonMs: 1140.9318, speedup: 46.82, maxDiff: 4.16e-17 },
  { baseline: 'syntropy', group: 'Discrete', name: 'PED h_sx (4 vars, 166 atoms)', rustMs: 3.0833, pythonMs: 129.1365, speedup: 41.88, maxDiff: 7.36e-16 },
  { baseline: 'syntropy', group: 'KNN', name: 'O-Information KSG (3 x 30k)', rustMs: 74.0914, pythonMs: 1760.9699, speedup: 23.77, maxDiff: 1.57e-15 },
  { baseline: 'syntropy', group: 'Discrete', name: 'Connected Info (4 vars, IPF)', rustMs: 0.0511, pythonMs: 1.1437, speedup: 22.37, maxDiff: 4.44e-16 },
  { baseline: 'syntropy', group: 'Discrete', name: 'Lempel-Ziv TC (3 x 8k)', rustMs: 0.9113, pythonMs: 19.3058, speedup: 21.19, maxDiff: 0.0 },
  { baseline: 'syntropy', group: 'KNN', name: 'Mutual Info KSG-1 (30k)', rustMs: 25.145, pythonMs: 501.2183, speedup: 19.93, maxDiff: 2.83e-15 },
  { baseline: 'syntropy', group: 'KNN', name: 'Sample Entropy (20k, m = 2)', rustMs: 17.2095, pythonMs: 190.0729, speedup: 11.04, maxDiff: 0.0 },
  { baseline: 'syntropy', group: 'KNN', name: 'KL Divergence WKV (3 x 30k)', rustMs: 23.8662, pythonMs: 145.0482, speedup: 6.08, maxDiff: 7.77e-16 },
  { baseline: 'syntropy', group: 'KNN', name: 'Differential Entropy (3 x 30k)', rustMs: 13.5913, pythonMs: 77.4859, speedup: 5.7, maxDiff: 3.11e-15 },
  { baseline: 'syntropy', group: 'Mixed', name: 'Mutual Info KNN (25k)', rustMs: 16.7966, pythonMs: 89.2692, speedup: 5.31, maxDiff: 2.62e-14 },
  { baseline: 'syntropy', group: 'Gaussian', name: 'PED (4 vars x 10k)', rustMs: 85.4069, pythonMs: 110.1732, speedup: 1.29, maxDiff: 9.77e-15 },
];
