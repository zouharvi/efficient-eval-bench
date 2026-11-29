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
