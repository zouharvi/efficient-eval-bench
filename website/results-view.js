// Pure calculations shared by the results table, visualizations, and tests.
(() => {
  "use strict";
  const metrics = ["mae_item", "mae_model", "corr_tau", "corr_wtau"];
  const lowerIsBetter = key => key.startsWith("mae_");

  function averageScenarios(entries, scenarioKeys) {
    return Object.fromEntries(metrics.map(key => {
      const values = scenarioKeys.map(scenario => entries[scenario]?.[key]).filter(Number.isFinite);
      return [key, {
        value: values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : null,
        count: values.length,
      }];
    }));
  }

  // Color anchors sampled from Tables 1–4 of paperdraft/draft_2411.pdf.
  // Fixed absolute scales keep the meaning of a color stable across scenarios.
  const scales = {
    corr_tau: [
      [0.8, [255, 207, 199]], [0.82, [252, 210, 192]],
      [0.84, [241, 212, 187]], [0.86, [231, 213, 181]],
      [0.88, [222, 215, 177]], [0.9, [214, 216, 172]],
      [0.92, [206, 217, 168]], [0.94, [199, 218, 165]],
      [0.96, [192, 219, 161]], [0.99, [183, 220, 156]],
      [1, [180, 220, 155]],
    ],
    mae_item: [
      [0, [169, 221, 150]], [0.01, [170, 221, 151]],
      [0.1, [183, 220, 156]], [0.2, [198, 218, 164]],
      [0.3, [216, 216, 173]], [0.4, [237, 212, 185]],
      [0.5, [255, 207, 199]],
    ],
    mae_model: [
      [0, [183, 220, 156]], [0.01, [195, 218, 162]],
      [0.02, [209, 217, 169]], [0.03, [224, 215, 177]],
      [0.04, [242, 212, 187]], [0.05, [255, 207, 199]],
    ],
  };
  scales.corr_wtau = scales.corr_tau;

  function scoreColor(key, value) {
    if (!Number.isFinite(value) || !scales[key]) return "";
    const stops = scales[key];
    const clamped = Math.max(stops[0][0], Math.min(stops[stops.length - 1][0], value));
    const upper = stops.findIndex(([limit]) => limit >= clamped);
    if (upper === 0) return `rgb(${stops[0][1].join(", ")})`;
    const [low, from] = stops[upper - 1];
    const [high, to] = stops[upper];
    const t = (clamped - low) / (high - low);
    return `rgb(${from.map((channel, i) => Math.round(channel + (to[i] - channel) * t)).join(", ")})`;
  }

  const baselineName = "Random (uniform)";

  // Gaussian kernel density with Scott's bandwidth, peak-normalized and cut at the data
  // range, as in scripts/03-dist_global.py. `at` is always sampled so colors can split there.
  function density(values, at, steps = 160) {
    const n = values.length;
    const mean = values.reduce((sum, value) => sum + value, 0) / n;
    const sd = Math.sqrt(values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / (n - 1));
    if (!(sd > 0)) return [];
    const bandwidth = sd * n ** -0.2;
    const min = Math.min(...values), max = Math.max(...values);
    const xs = Array.from({ length: steps + 1 }, (_, i) => min + (max - min) * i / steps);
    if (at > min && at < max) xs.push(at);
    xs.sort((a, b) => a - b);
    const heights = xs.map(x => values.reduce((sum, value) => sum + Math.exp(-0.5 * ((x - value) / bandwidth) ** 2), 0));
    const peak = Math.max(...heights);
    return xs.map((x, i) => [x, heights[i] / peak]);
  }

  globalThis.BenchmarkView = {
    metrics, lowerIsBetter, averageScenarios, scoreColor,
    baselineName, density,
  };
})();
