(async () => {
  "use strict";
  const { metrics, lowerIsBetter, baselineName, density } = BenchmarkView;
  // Axes run from worst to best and are shared by all scenarios and budgets.
  // The few negative correlations fall outside the axis.
  const metricInfo = {
    mae_item: { name: "Item-level Score Estimation", unit: "MAE ↓", axis: [0.6, 0] },
    mae_model: { name: "Benchmark-level Score Estimation", unit: "MAE ↓", axis: [0.6, 0] },
    corr_tau: { name: "Global Model Ranking", unit: "Kendall’s τ ↑", axis: [0, 1] },
    corr_wtau: { name: "Top-Weighted Model Ranking", unit: "Weighted τ ↑", axis: [0, 1] },
  };
  const WIDTH = 200, HEIGHT = 56;
  const groupSelect = document.getElementById("scenario-group");
  const budgetInput = document.getElementById("budget");
  const budgetValue = document.getElementById("budget-value");
  const tooltip = document.getElementById("tooltip");

  let data;
  try {
    const response = await fetch("../computed/07-results_budgets.json", { cache: "no-store" });
    if (!response.ok) throw new Error(`Results request failed (HTTP ${response.status}).`);
    data = await response.json();
  } catch (error) {
    const message = document.getElementById("load-error");
    message.textContent = window.location.protocol === "file:"
      ? "To load visualizations, run python3 website/run.py from the repository root, then open http://localhost:8000/website/visualizations.html."
      : `${error.message} Make sure computed/07-results_budgets.json is served alongside website/, then reload this page.`;
    message.hidden = false;
    return;
  }
  const scenarios = window.BENCHMARK_SCENARIOS.filter(item => data.scenarios[item.key]);
  const known = new Set(scenarios.map(item => item.key));
  for (const key of Object.keys(data.scenarios).sort()) {
    if (!known.has(key)) scenarios.push({ key, label: key, group: "Other scenarios" });
  }

  function element(tag, className, ...children) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    node.append(...children);
    return node;
  }

  function svgElement(tag, attributes) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
    return node;
  }

  const objectiveLabel = metric => [metricInfo[metric].name, element("span", "metric", metricInfo[metric].unit)];
  const format = value => value.toFixed(3).replace("-", "−");

  function makeChart(scenario, metric) {
    const { name, axis: [worst, best] } = metricInfo[metric];
    const x = value => (value - worst) / (best - worst) * WIDTH;
    const svg = svgElement("svg", { viewBox: `0 0 ${WIDTH} ${HEIGHT}`, preserveAspectRatio: "none", role: "img" });
    const cursor = svgElement("line", { class: "cursor", y1: 0, y2: HEIGHT, visibility: "hidden" });
    const node = element("figure", "chart", element("figcaption", "", ...objectiveLabel(metric)), svg,
      element("div", "ends", element("span", "", worst), element("span", "", best)));
    let methods = [];

    function area(points, className) {
      if (points.length < 2) return [];
      const top = points.map(([value, height]) => `${x(value).toFixed(2)},${(HEIGHT * (1 - height)).toFixed(2)}`);
      const d = `M${x(points[0][0]).toFixed(2)},${HEIGHT}L${top.join("L")}L${x(points[points.length - 1][0]).toFixed(2)},${HEIGHT}Z`;
      return [svgElement("path", { class: className, d })];
    }

    function update() {
      const step = Number(budgetInput.value);
      const results = data.scenarios[scenario.key];
      const random = results[baselineName][step][metric];
      methods = Object.entries(results)
        .map(([method, steps]) => ({ method, value: steps[step][metric] }))
        .filter(item => Number.isFinite(item.value));
      const values = methods.filter(item => item.method !== baselineName).map(item => item.value);
      const curve = density(values, random);
      const [below, above] = lowerIsBetter(metric) ? ["better", "worse"] : ["worse", "better"];
      const better = values.filter(value => lowerIsBetter(metric) ? value < random : value > random).length;
      svg.setAttribute("aria-label", `${name}: random sampling scores ${format(random)}; ${better} of ${values.length} methods are better.`);
      svg.replaceChildren(
        ...area(curve.filter(([value]) => value <= random), below),
        ...area(curve.filter(([value]) => value >= random), above),
        svgElement("line", { x1: x(random), x2: x(random), y1: 0, y2: HEIGHT }),
        cursor,
      );
    }

    svg.addEventListener("pointermove", event => {
      const box = svg.getBoundingClientRect();
      const pointer = (event.clientX - box.left) / box.width * WIDTH;
      const nearest = methods.reduce((a, b) => Math.abs(x(b.value) - pointer) < Math.abs(x(a.value) - pointer) ? b : a);
      cursor.setAttribute("x1", x(nearest.value));
      cursor.setAttribute("x2", x(nearest.value));
      cursor.setAttribute("visibility", "visible");
      tooltip.textContent = `${nearest.method} ${format(nearest.value)}`;
      tooltip.hidden = false;
      const left = Math.min(event.clientX + 12, document.documentElement.clientWidth - tooltip.offsetWidth - 8);
      tooltip.style.left = `${Math.max(8, left)}px`;
      tooltip.style.top = `${box.top - tooltip.offsetHeight - 4}px`;
    });
    svg.addEventListener("pointerleave", () => {
      cursor.setAttribute("visibility", "hidden");
      tooltip.hidden = true;
    });
    return { node, update };
  }

  window.addEventListener("scroll", () => { tooltip.hidden = true; }, { passive: true });

  const charts = [];
  const rows = scenarios.map(scenario => {
    const cells = metrics.map(metric => makeChart(scenario, metric));
    charts.push(...cells);
    return element("section", "row scenario", element("h2", "", scenario.label), ...cells.map(cell => cell.node));
  });
  document.getElementById("objectives").append(...metrics.map(metric => element("div", "", ...objectiveLabel(metric))));
  document.getElementById("charts").append(...rows);

  function updateBudget() {
    const percent = `${Math.round(data.budgets[budgetInput.value] * 100)}%`;
    budgetValue.textContent = percent;
    budgetInput.setAttribute("aria-valuetext", percent);
    charts.forEach(chart => chart.update());
  }

  function updateGroup() {
    rows.forEach((row, i) => { row.hidden = groupSelect.value !== "all" && scenarios[i].group !== groupSelect.value; });
  }

  for (const group of new Set(scenarios.map(scenario => scenario.group))) groupSelect.append(new Option(group, group));
  const requested = new URLSearchParams(window.location.search).get("group");
  if ([...groupSelect.options].some(option => option.value === requested)) groupSelect.value = requested;
  budgetInput.max = data.budgets.length - 1;
  budgetInput.value = Math.floor((data.budgets.length - 1) / 2);
  groupSelect.disabled = budgetInput.disabled = false;
  budgetInput.addEventListener("input", updateBudget);
  groupSelect.addEventListener("change", () => {
    updateGroup();
    const url = new URL(window.location.href);
    if (groupSelect.value === "all") url.searchParams.delete("group");
    else url.searchParams.set("group", groupSelect.value);
    try { window.history.replaceState(null, "", url); } catch { /* File previews may restrict history. */ }
  });
  updateGroup();
  updateBudget();
})();
