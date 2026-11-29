// Pure calculations shared by the table and its checks.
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

  globalThis.BenchmarkView = { metrics, lowerIsBetter, averageScenarios };
})();
