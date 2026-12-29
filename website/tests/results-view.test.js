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

// Appendix color scales and comparisons with random sampling.
(() => {
  "use strict";
  const { compareScenario, histogramLayout, histogramBins } = BenchmarkView;
  const { scoreColor } = BenchmarkView;
  const assert = (condition, message) => { if (!condition) throw new Error(message); };
  const scores = (mae, tau) => ({ mae_item: mae, mae_model: mae, corr_tau: tau, corr_wtau: tau });
  const fixture = {
    "Random (uniform)": { base: scores(0.2, 0.7), other: scores(null, null) },
    Better: { base: scores(0.1, 0.9) },
    Worse: { base: scores(0.3, 0.5) },
    Equal: { base: scores(0.2, 0.7) },
    "Rounding noise": { base: scores(0.2 + 1e-14, 0.7 - 1e-14) },
    "Small real gain": { base: scores(0.2 - 1e-7, 0.7 + 1e-7) },
    "Random (nonsquare)": { base: scores(0.15, 0.8) },
    Missing: {},
    Invalid: { base: scores(null, Infinity) },
  };
  for (const metric of BenchmarkView.metrics) {
    const comparison = compareScenario(fixture, "base", metric);
    assert(comparison.better.length === 3 && comparison.worse.length === 1, `${metric}: respect the objective's direction`);
    assert(comparison.tied.length === 2, `${metric}: count exact ties and floating-point noise separately`);
    assert(comparison.missing.length === 2, `${metric}: exclude unavailable values`);
    assert(comparison.total === 6, `${metric}: exclude only uniform random, retaining other sampling variants`);
    assert(comparison.better.some(item => item.method === "Small real gain"), "Do not classify from rounded display values");
    const missingBaseline = compareScenario(fixture, "other", metric);
    assert(missingBaseline.baseline === null && missingBaseline.total === 0 && missingBaseline.missing.length === 8, "Missing baseline must not produce comparisons");
    const missingScenario = compareScenario(fixture, "absent", metric);
    assert(missingScenario.total === 0, "Unknown scenarios have no comparisons");
    const layout = histogramLayout([comparison]);
    const bins = histogramBins(comparison, layout);
    assert(bins.reduce((sum, bin) => sum + bin.methods.length, 0) === 4, "Histogram counts must conserve all non-tied observations");
    assert(bins.every(bin => bin.start >= 0 || bin.end <= 0), "No bin may cross the random baseline");
    assert(bins.every(bin => bin.methods.every(item => bin.outcome === "better" ? item.difference > 0 : item.difference < 0)), "Every bar must have the correct comparison color");
  }
  const boundaryComparison = { worse: [{ difference: -0.2 }], better: [{ difference: 0.2 }, { difference: 0.1 }], tied: [] };
  const boundaryBins = histogramBins(boundaryComparison, { first: -2, last: 2, width: 0.1 });
  assert(boundaryBins[0].methods.length === 1 && boundaryBins[3].methods.length === 2, "Both endpoints must be included exactly once");
  const narrow = [{ worse: [{ difference: -0.2 }], better: [{ difference: 0.2 }] }];
  const wide = [{ worse: [{ difference: -0.9 }], better: [{ difference: 0.5 }] }];
  const extended = histogramLayout(narrow, wide);
  assert(extended.width === histogramLayout(narrow).width, "Extra comparisons must not change the bin width");
  assert(extended.first * extended.width <= -0.9 && extended.last * extended.width >= 0.5, "Extra comparisons must fit on the axis");
  const emptyLayout = histogramLayout([{ better: [], worse: [] }]);
  assert(Number.isFinite(emptyLayout.width) && emptyLayout.width > 0, "Empty and all-tied charts require finite axes");
  assert(histogramBins({ worse: [], better: [] }, emptyLayout).every(bin => bin.methods.length === 0), "Ties must not become histogram observations");

  assert(scoreColor("corr_tau", 0.8) === "rgb(255, 207, 199)", "Ranking red endpoint must match the appendix");
  assert(scoreColor("corr_tau", 1) === "rgb(180, 220, 155)", "Ranking green endpoint must match the appendix");
  assert(scoreColor("corr_wtau", 0.9) === scoreColor("corr_tau", 0.9), "Both ranking objectives share an appendix scale");
  assert(scoreColor("mae_model", 0.02) === "rgb(209, 217, 169)", "Benchmark MAE color anchor must match the appendix");
  assert(scoreColor("mae_item", 0.1) === "rgb(183, 220, 156)", "Item MAE color anchor must match the appendix");
  assert(scoreColor("mae_model", 0.1) === scoreColor("mae_model", 0.05), "Out-of-range scores must clamp to the endpoint");
  assert(scoreColor("corr_tau", -1) === scoreColor("corr_tau", 0.8), "Low correlations must clamp to red");
  for (const value of [null, undefined, NaN, Infinity]) assert(scoreColor("mae_item", value) === "", "Missing scores must remain unshaded");
})();
