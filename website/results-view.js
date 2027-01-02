// Pure calculations shared by the results table and visualizations.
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

  // Diverging Oklab cell coloring matching typst/macros.typ (div_color + cell_colored_*).
  const toLinear = c => c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
  const fromLinear = c => c <= 0.0031308 ? 12.92 * c : 1.055 * (c ** (1 / 2.4)) - 0.055;

  function hexToOklab(hex) {
    const n = parseInt(hex.slice(1), 16);
    const r = toLinear(((n >> 16) & 255) / 255);
    const g = toLinear(((n >> 8) & 255) / 255);
    const b = toLinear((n & 255) / 255);
    const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
    const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
    const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
    return [
      0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
      1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
      0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
    ];
  }

  function oklabToRgb([L, a, b]) {
    const l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3;
    const m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3;
    const s = (L - 0.0894841775 * a - 1.2914855480 * b) ** 3;
    const toByte = c => Math.round(Math.min(1, Math.max(0, fromLinear(c))) * 255);
    const r = toByte(+4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s);
    const g = toByte(-1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s);
    const bl = toByte(-0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s);
    return `rgb(${r}, ${g}, ${bl})`;
  }

  const NEUTRAL = hexToOklab("#eceff3");
  const GOOD = hexToOklab("#68e397");
  const BAD = hexToOklab("#ff8f8f");
  const anchors = {
    corr_tau: [0.62, 0.78, 0.92],
    corr_wtau: [0.65, 0.82, 0.94],
    mae_item: [0.38, 0.30, 0.14],
    mae_model: [0.10, 0.03, 0.01],
  };

  function scoreColor(key, value) {
    if (!Number.isFinite(value) || !anchors[key]) return "";
    const [worst, mid, best] = anchors[key];
    const v = Math.sign(value) * Math.round((Math.abs(value) + Number.EPSILON) * 100) / 100;
    const isGood = best > worst ? v >= mid : v <= mid;
    const endpoint = isGood ? GOOD : BAD;
    const span = (isGood ? best : worst) - mid;
    const t = Math.min(1, Math.max(0, (v - mid) / span));
    const p = Math.pow(t, 0.75);
    return oklabToRgb(NEUTRAL.map((c, i) => (1 - p) * c + p * endpoint[i]));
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
