// Run: node --require ./website/results-view.js website/tests/results-view.test.js
(() => {
  const { averageScenarios } = BenchmarkView;
  const assert = (condition, message) => { if (!condition) throw new Error(message); };
  const near = (actual, expected) => Math.abs(actual - expected) < 1e-12;
  const averages = averageScenarios({
    a: { mae_item: 0.2, mae_model: null, corr_tau: 0, corr_wtau: NaN },
    b: { mae_item: 0.6, mae_model: 0.1, corr_tau: 1, corr_wtau: Infinity },
    ignored: { mae_item: 100 },
  }, ["a", "b", "missing"]);
  assert(near(averages.mae_item.value, 0.4), "Scenarios must receive equal weight");
  assert(averages.mae_item.count === 2, "Missing scenarios must not count as zero");
  assert(averages.mae_model.value === 0.1 && averages.mae_model.count === 1, "Null values must be excluded");
  assert(averages.corr_tau.value === 0.5 && averages.corr_tau.count === 2, "Zero is a valid score");
  assert(averages.corr_wtau.value === null && averages.corr_wtau.count === 0, "Non-finite values must be excluded");
  assert(averageScenarios({}, []).mae_item.value === null, "Empty means must be unavailable");
})();

// Appendix color scales and density curves.
(() => {
  "use strict";
  const { density, scoreColor } = BenchmarkView;
  const assert = (condition, message) => { if (!condition) throw new Error(message); };
  // Reference heights from scipy.stats.gaussian_kde, divided by their maximum over these points.
  const curve = density([0.1, 0.2, 0.25, 0.7], 0.3, 4);
  const expected = [[0.1, 0.944408327610], [0.25, 1.000000000000], [0.3, 0.926592268177], [0.4, 0.721774804237], [0.55, 0.495000665404], [0.7, 0.405756923215]];
  assert(curve.length === expected.length, "The split point must be sampled");
  curve.forEach(([x, height], i) => assert(Math.abs(x - expected[i][0]) < 1e-9 && Math.abs(height - expected[i][1]) < 1e-9, "Density must match scipy"));
  assert(density([0.1, 0.2, 0.7], 0.9, 4).length === 5, "A split outside the data must not extend the curve");
  assert(density([0.5, 0.5], 0.5).length === 0 && density([0.5], 0.5).length === 0, "Constant data has no density");

  assert(scoreColor("corr_tau", 0.8) === "rgb(255, 207, 199)", "Ranking red endpoint must match the appendix");
  assert(scoreColor("corr_tau", 1) === "rgb(180, 220, 155)", "Ranking green endpoint must match the appendix");
  assert(scoreColor("corr_wtau", 0.9) === scoreColor("corr_tau", 0.9), "Both ranking objectives share an appendix scale");
  assert(scoreColor("mae_model", 0.02) === "rgb(209, 217, 169)", "Benchmark MAE color anchor must match the appendix");
  assert(scoreColor("mae_item", 0.1) === "rgb(183, 220, 156)", "Item MAE color anchor must match the appendix");
  assert(scoreColor("mae_model", 0.1) === scoreColor("mae_model", 0.05), "Out-of-range scores must clamp to the endpoint");
  assert(scoreColor("corr_tau", -1) === scoreColor("corr_tau", 0.8), "Low correlations must clamp to red");
  for (const value of [null, undefined, NaN, Infinity]) assert(scoreColor("mae_item", value) === "", "Missing scores must remain unshaded");
})();
