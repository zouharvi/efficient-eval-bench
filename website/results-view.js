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

  // Each finite non-baseline method contributes once per scenario and objective.
  const baselineName = "Random (uniform)";
  const tieTolerance = 1e-12;

  function compareScenario(results, scenario, metric) {
    const baseline = results[baselineName]?.[scenario]?.[metric];
    const comparison = {
      baseline: Number.isFinite(baseline) ? baseline : null,
      better: [], worse: [], tied: [], missing: [],
    };
    for (const [method, entries] of Object.entries(results)) {
      if (method === baselineName) continue;
      const value = entries[scenario]?.[metric];
      if (!Number.isFinite(value) || !Number.isFinite(baseline)) {
        comparison.missing.push(method);
        continue;
      }
      const difference = lowerIsBetter(metric) ? baseline - value : value - baseline;
      const outcome = Math.abs(difference) <= tieTolerance ? "tied" : difference > 0 ? "better" : "worse";
      comparison[outcome].push({ method, value, difference: outcome === "tied" ? 0 : difference });
    }
    comparison.total = comparison.better.length + comparison.worse.length + comparison.tied.length;
    return comparison;
  }

  // Use a shared, zero-aligned bin layout for every scenario of an objective.
  // Zero is a bin edge so a bin never mixes better and worse methods.
  // Bin width comes from `comparisons` alone; `extra` comparisons only extend the range.
  function histogramLayout(comparisons, extra = []) {
    const differencesOf = list => list.flatMap(c => [...c.worse, ...c.better].map(item => item.difference));
    const differences = differencesOf(comparisons);
    const all = [...differences, ...differencesOf(extra)];
    const min = Math.min(0, ...differences);
    const max = Math.max(0, ...differences);
    const rough = (max - min || 0.2) / 14;
    const power = 10 ** Math.floor(Math.log10(rough));
    const width = [1, 2, 2.5, 5, 10].find(step => step * power >= rough) * power;
    const first = Math.min(-1, Math.floor(Math.min(0, ...all) / width));
    const last = Math.max(1, Math.ceil(Math.max(0, ...all) / width));
    return { width, first, last };
  }

  function histogramBins(comparison, layout) {
    const { width, first, last } = layout;
    const bins = Array.from({ length: last - first }, (_, i) => ({
      start: (first + i) * width, end: (first + i + 1) * width,
      outcome: first + i < 0 ? "worse" : "better", methods: [],
    }));
    for (const item of [...comparison.worse, ...comparison.better]) {
      const index = Math.max(0, Math.min(bins.length - 1, Math.floor(item.difference / width) - first));
      bins[index].methods.push(item);
    }
    return bins;
  }

  globalThis.BenchmarkView = {
    metrics, lowerIsBetter, averageScenarios, scoreColor,
    baselineName, tieTolerance, compareScenario, histogramLayout, histogramBins,
  };
})();
