(async () => {
  "use strict";
  const { metrics, lowerIsBetter, averageScenarios, scoreColor } = BenchmarkView;
  const resultsSection = document.getElementById("results");
  const controls = document.querySelectorAll(".controls select, [data-sort]");
  resultsSection.setAttribute("aria-busy", "true");
  controls.forEach(control => { control.disabled = true; });
  let data;
  try {
    const response = await fetch("../computed/01-results_all.toml", { cache: "no-store" });
    if (!response.ok) throw new Error(`Results request failed (HTTP ${response.status}).`);
    const results = parseResultsToml(await response.text());
    const available = new Set(Object.values(results).flatMap(entries => Object.keys(entries)));
    const scenarios = window.BENCHMARK_SCENARIOS.filter(item => available.has(item.key));
    const known = new Set(scenarios.map(item => item.key));
    for (const key of [...available].sort()) {
      if (!known.has(key)) scenarios.push({ key, label: key, group: "Other scenarios", description: "See the repository for this scenario’s definition." });
    }
    const averages = Object.fromEntries(Object.entries(results).map(([method, entries]) => [method, averageScenarios(entries, [...available])]));
    scenarios.unshift({
      key: "all", label: "All scenarios averaged", group: "Overview",
      description: "Equal-weight mean across scenarios; missing values excluded.",
    });
    data = { results, scenarios, averages, scenarioCount: available.size };
  } catch (error) {
    document.getElementById("result-status").textContent = "Results could not be loaded.";
    const message = document.getElementById("load-error");
    message.textContent = window.location.protocol === "file:"
      ? "To load the results, serve the repository root with python3 -m http.server 8000, then open http://localhost:8000/website/."
      : `${error.message} Make sure computed/01-results_all.toml is served alongside website/, then reload this page.`;
    message.hidden = false;
    return;
  } finally {
    resultsSection.setAttribute("aria-busy", "false");
  }

  const baseline = "Random (uniform)";
  const metricNames = {
    method: "method name", corr_tau: "Global Model Ranking", corr_wtau: "Top-Weighted Model Ranking",
    mae_model: "Benchmark-level Score Estimation", mae_item: "Item-level Score Estimation",
  };
  const scenario = document.getElementById("scenario");
  const status = document.getElementById("result-status");
  const groups = new Map();
  scenario.replaceChildren();
  for (const item of data.scenarios) {
    if (!groups.has(item.group)) {
      const group = document.createElement("optgroup");
      group.label = item.group;
      groups.set(item.group, group);
      scenario.append(group);
    }
    groups.get(item.group).append(new Option(item.label, item.key));
  }
  controls.forEach(control => { control.disabled = false; });
  let sortKey = "corr_tau";
  let ascending = false;
  const requestedScenario = new URLSearchParams(window.location.search).get("scenario");
  scenario.value = data.scenarios.some(item => item.key === requestedScenario) ? requestedScenario : "base";

  function numericValue(method, key) {
    return scenario.value === "all"
      ? data.averages[method]?.[key]?.value ?? null
      : data.results[method]?.[scenario.value]?.[key] ?? null;
  }

  function sortedMethods() {
    return Object.keys(data.results).sort((a, b) => {
      if (sortKey === "method") return (ascending ? 1 : -1) * a.localeCompare(b);
      const av = numericValue(a, sortKey);
      const bv = numericValue(b, sortKey);
      if (!Number.isFinite(av)) return Number.isFinite(bv) ? 1 : a.localeCompare(b);
      if (!Number.isFinite(bv)) return -1;
      return (ascending ? av - bv : bv - av) || a.localeCompare(b);
    });
  }

  function format(value) {
    if (!Number.isFinite(value)) return "—";
    const rounded = Math.abs(value) < 0.0005 ? 0 : value;
    return rounded.toFixed(3).replace("-", "−");
  }

  function makeRow(method) {
    const row = document.createElement("tr");
    if (method === baseline) row.className = "baseline-row";
    const name = document.createElement("th");
    name.scope = "row";
    name.textContent = method;
    row.append(name);
    for (const key of metrics) {
      const cell = document.createElement("td");
      const value = numericValue(method, key);
      if (key === sortKey) cell.classList.add("sorted-cell");
      cell.style.backgroundColor = scoreColor(key, value);
      cell.textContent = format(value);
      cell.title = `${metricNames[key]}: ${Number.isFinite(value) ? value : "not available"}`;
      if (scenario.value === "all") {
        cell.title += `; ${data.averages[method][key].count} of ${data.scenarioCount} scenarios`;
      }
      row.append(cell);
    }
    return row;
  }

  function render() {
    const current = data.scenarios.find(item => item.key === scenario.value);
    document.getElementById("table-caption").textContent = `${current.label}. Absolute scores. Sorted by ${metricNames[sortKey]}, ${ascending ? "ascending" : "descending"}.`;
    const all = sortedMethods();
    document.getElementById("result-rows").replaceChildren(...all.map(makeRow));
    status.textContent = `${current.label}. ${all.length} methods, sorted by ${metricNames[sortKey]}, ${ascending ? "ascending" : "descending"}.`;
    for (const button of document.querySelectorAll("[data-sort]")) {
      const key = button.dataset.sort;
      const direction = key === sortKey ? (ascending ? "ascending" : "descending") : "none";
      button.parentElement.setAttribute("aria-sort", direction);
      button.setAttribute("aria-label", `Sort by ${metricNames[key]}`);

    }
  }

  scenario.addEventListener("change", () => {
    render();
    const url = new URL(window.location.href);
    if (scenario.value === "base") url.searchParams.delete("scenario");
    else url.searchParams.set("scenario", scenario.value);
    try { window.history.replaceState(null, "", url); } catch { /* File previews may restrict history. */ }
  });
  document.querySelectorAll("[data-sort]").forEach(button => {
    button.addEventListener("click", () => {
      const key = button.dataset.sort;
      ascending = key === sortKey ? !ascending : key === "method" || lowerIsBetter(key);
      sortKey = key;
      render();
    });
  });
  render();
})();
