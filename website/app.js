(async () => {
  "use strict";
  const { metrics, lowerIsBetter, averageScenarios, scoreColor } = BenchmarkView;
  const resultsSection = document.getElementById("results");
  const sortButtons = document.querySelectorAll("[data-sort]");
  resultsSection.setAttribute("aria-busy", "true");
  sortButtons.forEach(button => { button.disabled = true; });
  let data;
  try {
    const response = await fetch("computed/01-results_all.toml", { cache: "no-store" });
    if (!response.ok) throw new Error(`Results request failed (HTTP ${response.status}).`);
    const results = parseResultsToml(await response.text());
    const available = new Set(Object.values(results).flatMap(entries => Object.keys(entries)));
    const scenarios = window.BENCHMARK_SCENARIOS.filter(item => available.has(item.key));
    const known = new Set(scenarios.map(item => item.key));
    for (const key of [...available].sort()) {
      if (!known.has(key)) scenarios.push({ key, label: key, shortLabel: key, group: "Other scenarios", description: "See the repository for this scenario’s definition." });
    }
    const averages = Object.fromEntries(Object.entries(results).map(([method, entries]) => [method, averageScenarios(entries, [...available])]));
    scenarios.unshift({
      key: "all",
      label: "All scenarios",
      shortLabel: "All scenarios",
      group: "Overview",
      description: "Average across all 26 scenarios.",
    });
    data = { results, scenarios, averages, scenarioCount: available.size };
  } catch (error) {
    document.getElementById("result-status").textContent = "Results could not be loaded.";
    const message = document.getElementById("load-error");
    message.textContent = window.location.protocol === "file:"
      ? "Serve the website directory over HTTP (for example: php -S localhost:8000 -t website), then open http://localhost:8000/."
      : `${error.message} Make sure computed/01-results_all.toml is present inside website/computed/, then reload this page.`;
    message.hidden = false;
    return;
  } finally {
    resultsSection.setAttribute("aria-busy", "false");
  }

  const metricNames = {
    method: "average rank",
    mae_item: "Item Score",
    mae_model: "Model Score",
    corr_tau: "Global Ranking",
    corr_wtau: "Top Ranking",
  };
  const tilesContainer = document.getElementById("scenario-tiles");
  const scenarioDescription = document.getElementById("scenario-description");
  const status = document.getElementById("result-status");

  const requestedScenario = new URLSearchParams(window.location.search).get("scenario");
  let currentScenario = data.scenarios.some(item => item.key === requestedScenario) ? requestedScenario : "base";
  let sortKey = "method";
  let ascending = true;

  const tileButtons = [];
  const scenarioRows = new Map();
  for (const item of data.scenarios) {
    const group = item.group || "Other scenarios";
    if (!scenarioRows.has(group)) {
      const row = document.createElement("div");
      row.className = "scenario-row";
      scenarioRows.set(group, row);
    }
    const button = document.createElement("button");
    button.type = "button";
    button.className = "scenario-tile";
    button.dataset.scenario = item.key;
    button.textContent = item.shortLabel || item.label;
    button.title = item.description ? `${item.label} — ${item.description}` : item.label;
    button.addEventListener("click", () => {
      if (currentScenario === item.key) return;
      currentScenario = item.key;
      render();
      const url = new URL(window.location.href);
      if (currentScenario === "base") url.searchParams.delete("scenario");
      else url.searchParams.set("scenario", currentScenario);
      try { window.history.replaceState(null, "", url); } catch { /* File previews may restrict history. */ }
    });
    scenarioRows.get(group).append(button);
    tileButtons.push(button);
  }
  tilesContainer.replaceChildren(...scenarioRows.values());
  sortButtons.forEach(button => { button.disabled = false; });

  function numericValue(method, key) {
    return currentScenario === "all"
      ? data.averages[method]?.[key]?.value ?? null
      : data.results[method]?.[currentScenario]?.[key] ?? null;
  }

  function averageRanks(allMethods) {
    const rankSums = Object.fromEntries(allMethods.map(method => [method, 0]));
    for (const key of metrics) {
      const lower = lowerIsBetter(key);
      const finite = [];
      for (const method of allMethods) {
        const value = numericValue(method, key);
        if (Number.isFinite(value)) finite.push({ method, value });
        else rankSums[method] += allMethods.length + 1;
      }
      finite.sort((a, b) => lower ? a.value - b.value : b.value - a.value);
      for (let i = 0; i < finite.length; ) {
        let j = i + 1;
        while (j < finite.length && finite[j].value === finite[i].value) j++;
        const tieRank = (i + 1 + j) / 2;
        for (let k = i; k < j; k++) rankSums[finite[k].method] += tieRank;
        i = j;
      }
    }
    return Object.fromEntries(allMethods.map(method => [method, rankSums[method] / metrics.length]));
  }

  function sortedMethods() {
    const allMethods = Object.keys(data.results);
    if (sortKey === "method") {
      const ranks = averageRanks(allMethods);
      return allMethods.sort((a, b) => (ranks[a] - ranks[b]) || a.localeCompare(b));
    }
    return allMethods.sort((a, b) => {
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
    const name = document.createElement("th");
    name.scope = "row";
    const href = window.BENCHMARK_METHOD_LINKS?.[method];
    if (href) {
      const link = document.createElement("a");
      link.href = href;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.textContent = method;
      name.append(link);
    } else {
      name.textContent = method;
    }
    row.append(name);
    for (const key of metrics) {
      const cell = document.createElement("td");
      const value = numericValue(method, key);
      cell.style.backgroundColor = scoreColor(key, value);
      cell.textContent = format(value);
      cell.title = `${metricNames[key]}: ${Number.isFinite(value) ? value : "not available"}`;
      if (currentScenario === "all") {
        cell.title += `; ${data.averages[method][key].count} of ${data.scenarioCount} scenarios`;
      }
      row.append(cell);
    }
    return row;
  }

  function render() {
    const current = data.scenarios.find(item => item.key === currentScenario);
    for (const button of tileButtons) {
      button.setAttribute("aria-pressed", String(button.dataset.scenario === currentScenario));
    }
    scenarioDescription.textContent = current.description ? `${current.label}: ${current.description}` : current.label;
    document.getElementById("table-caption").textContent = `${current.label}. Absolute scores. Sorted by ${metricNames[sortKey]}, ${ascending ? "ascending" : "descending"}.`;
    const all = sortedMethods();
    document.getElementById("result-rows").replaceChildren(...all.map(makeRow));
    status.textContent = `${current.label}. ${all.length} methods, sorted by ${metricNames[sortKey]}, ${ascending ? "ascending" : "descending"}.`;
    for (const button of sortButtons) {
      const key = button.dataset.sort;
      const direction = key === sortKey ? (ascending ? "ascending" : "descending") : "none";
      button.parentElement.setAttribute("aria-sort", direction);
      button.setAttribute("aria-label", `Sort by ${metricNames[key]} (best to worst)`);
    }
  }

  sortButtons.forEach(button => {
    button.addEventListener("click", () => {
      const key = button.dataset.sort;
      sortKey = key;
      ascending = key === "method" || lowerIsBetter(key);
      render();
    });
  });
  render();
})();
