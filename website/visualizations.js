(async () => {
  "use strict";
  const { metrics, compareScenario, histogramLayout, histogramBins } = BenchmarkView;
  const metricInfo = {
    mae_item: { name: "Item-level Score Estimation", unit: "Item MAE", direction: "lower is better" },
    mae_model: { name: "Benchmark-level Score Estimation", unit: "Benchmark MAE", direction: "lower is better" },
    corr_tau: { name: "Global Model Ranking", unit: "Kendall’s Tau", direction: "higher is better" },
    corr_wtau: { name: "Top-Weighted Model Ranking", unit: "Weighted Tau", direction: "higher is better" },
  };
  const main = document.getElementById("visualizations");
  const status = document.getElementById("visualization-status");
  const groupSelect = document.getElementById("scenario-group");
  const objectiveSelect = document.getElementById("objective");
  main.setAttribute("aria-busy", "true");
  let results, scenarios;
  try {
    const response = await fetch("../computed/01-results_all.toml", { cache: "no-store" });
    if (!response.ok) throw new Error(`Results request failed (HTTP ${response.status}).`);
    results = parseResultsToml(await response.text());
    const available = new Set(Object.values(results).flatMap(entries => Object.keys(entries)));
    scenarios = window.BENCHMARK_SCENARIOS.filter(item => available.has(item.key));
    const known = new Set(scenarios.map(item => item.key));
    for (const key of [...available].sort()) {
      if (!known.has(key)) scenarios.push({ key, label: key, group: "Other scenarios", description: "See the repository for this scenario’s definition." });
    }
  } catch (error) {
    const message = document.getElementById("load-error");
    message.textContent = window.location.protocol === "file:"
      ? "To load visualizations, run python3 website/run.py from the repository root, then open http://localhost:8000/website/visualizations.html."
      : `${error.message} Make sure computed/01-results_all.toml is served alongside website/, then reload this page.`;
    message.hidden = false;
    status.textContent = "Visualizations could not be loaded.";
    return;
  } finally {
    main.setAttribute("aria-busy", "false");
  }

  // Per-budget results cover only some scenarios; without them the averages still work.
  let budgets = {};
  try {
    const response = await fetch("../computed/07-results_budgets.json", { cache: "no-store" });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    budgets = await response.json();
  } catch (error) {
    const message = document.getElementById("load-error");
    message.textContent = `Sample-budget sliders are unavailable: computed/07-results_budgets.json could not be loaded (${error.message}).`;
    message.hidden = false;
  }

  const comparisons = new Map(scenarios.map(scenario => [scenario.key,
    Object.fromEntries(metrics.map(metric => [metric, compareScenario(results, scenario.key, metric)])),
  ]));
  const budgetComparisons = new Map(Object.entries(budgets).map(([key, { results: byBudget, budgets: steps }]) => [key,
    Object.fromEntries(metrics.map(metric => [metric, steps.map((_, step) => compareScenario(byBudget, step, metric))])),
  ]));
  // Axes cover every slider position, so bars move while the scales stay put.
  const layouts = Object.fromEntries(metrics.map(metric => {
    const values = scenarios.map(scenario => comparisons.get(scenario.key)[metric]);
    const budgetValues = [...budgetComparisons.values()].flatMap(item => item[metric]);
    const layout = histogramLayout(values, budgetValues);
    const peak = Math.max(1, ...[...values, ...budgetValues].flatMap(value => histogramBins(value, layout).map(bin => bin.methods.length)));
    const yStep = Math.max(1, Math.ceil(peak / 4));
    return [metric, { ...layout, yMax: yStep * 4, yStep }];
  }));
  for (const group of new Set(scenarios.map(scenario => scenario.group))) {
    groupSelect.append(new Option(group, group));
  }
  const params = new URLSearchParams(window.location.search);
  if ([...groupSelect.options].some(option => option.value === params.get("group"))) groupSelect.value = params.get("group");
  if (metrics.includes(params.get("objective"))) objectiveSelect.value = params.get("objective");
  groupSelect.disabled = false;
  objectiveSelect.disabled = false;

  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function svgElement(tag, attributes, text) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function number(value, signed = false) {
    if (!Number.isFinite(value)) return "unavailable";
    const abs = Math.abs(value);
    const text = abs > 0 && abs < 0.0005 ? abs.toExponential(2) : abs.toFixed(3);
    return `${value < 0 ? "−" : signed && value > 0 ? "+" : ""}${text}`;
  }

  function drawChart(svg, comparison, metric, width) {
    const layout = layouts[metric];
    const bins = histogramBins(comparison, layout);
    const height = 190, left = 32, right = width - 8, top = 32, bottom = 132;
    const xMin = layout.first * layout.width, xMax = layout.last * layout.width;
    const x = value => left + (value - xMin) / (xMax - xMin) * (right - left);
    const y = count => bottom - count / layout.yMax * (bottom - top);
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    svg.replaceChildren();
    svg.append(svgElement("title", {}, `${comparison.worse.length} worse, ${comparison.tied.length} tied, ${comparison.better.length} better than random.`));
    svg.append(svgElement("desc", {}, "Histogram of method counts by improvement over random. Negative differences are worse; positive differences are better. Hover over a bar for method names."));
    svg.append(svgElement("text", { x: left, y: 18 }, "Methods"));
    for (let count = 0; count <= layout.yMax; count += layout.yStep) {
      svg.append(svgElement("line", { x1: left, x2: right, y1: y(count), y2: y(count), class: "grid-line" }));
      svg.append(svgElement("text", { x: left - 8, y: y(count) + 5, "text-anchor": "end" }, count));
    }
    bins.forEach((bin, index) => {
      if (!bin.methods.length) return;
      const rect = svgElement("rect", {
        x: x(bin.start) + 1, y: y(bin.methods.length),
        width: Math.max(1, x(bin.end) - x(bin.start) - 2), height: bottom - y(bin.methods.length),
        class: `bar-${bin.outcome}`,
      });
      rect.append(svgElement("title", {}, `${number(bin.start, true)} ≤ improvement ${index === bins.length - 1 ? "≤" : "<"} ${number(bin.end, true)}: ${bin.methods.length} ${bin.outcome} than random\n${bin.methods.map(item => `${item.method}: ${number(item.difference, true)}`).join("\n")}`));
      svg.append(rect);
    });
    svg.append(svgElement("line", { x1: left, x2: right, y1: bottom, y2: bottom, class: "axis-line" }));
    svg.append(svgElement("line", { x1: x(0), x2: x(0), y1: top - 5, y2: bottom, class: "zero-line" }));
    // Keep the baseline label clear of both the left-hand axis title and chart edge.
    const labelX = Math.max(left + 95, Math.min(right - 28, x(0)));
    svg.append(svgElement("text", { x: labelX, y: 18, "text-anchor": "middle" }, "Random"));
    for (const value of [xMin, 0, xMax]) {
      if (value === xMin && x(0) - left < 48) continue;
      if (value === xMax && right - x(0) < 48) continue;
      const anchor = value === xMin ? "start" : value === xMax ? "end" : "middle";
      svg.append(svgElement("text", { x: x(value), y: bottom + 24, "text-anchor": anchor }, value === 0 ? "0" : number(value, true)));
    }
    const unit = metric.startsWith("mae_") ? "MAE" : "Tau";
    svg.append(svgElement("text", { x: (left + right) / 2, y: height - 8, "text-anchor": "middle" }, `Improvement (${unit})`));
  }

  // Redraw at the actual card width so axis text remains readable on phones.
  const chartData = new WeakMap();
  const observer = typeof ResizeObserver === "function" ? new ResizeObserver(entries => {
    for (const entry of entries) {
      const data = chartData.get(entry.target);
      const width = Math.max(200, Math.round(entry.contentRect.width));
      if (data && width !== data.width) {
        data.width = width;
        drawChart(entry.target, data.comparison, data.metric, width);
      }
    }
  }) : null;

  // Slider position 0 is the all-budget average; position i > 0 is budgets[i - 1].
  const budgetPosition = new Map();

  function comparisonFor(key, metric) {
    const position = budgetPosition.get(key) || 0;
    return position ? budgetComparisons.get(key)[metric][position - 1] : comparisons.get(key)[metric];
  }

  function budgetSlider(scenario, metric, onChange) {
    const { budgets: steps, total_samples: total } = budgets[scenario.key];
    const percent = step => `${Math.round(step.fraction * 100)}%`;
    const wrap = element("div", "budget-control");
    const text = element("div", "budget-label");
    const value = element("strong");
    text.append(element("span", "", "Samples"), value);
    const input = element("input");
    Object.assign(input, { type: "range", min: 0, max: steps.length, step: 1 });
    input.setAttribute("aria-label", `Number of samples, ${scenario.label}, ${metricInfo[metric].name}`);
    const ends = element("div", "budget-ends");
    ends.setAttribute("aria-hidden", "true");
    ends.append(element("span", "", "Average"), element("span", "", percent(steps[steps.length - 1])));
    wrap.append(text, input, ends);
    input.addEventListener("input", () => onChange(Number(input.value)));
    return {
      node: wrap,
      sync() {
        const position = budgetPosition.get(scenario.key) || 0;
        const step = steps[position - 1];
        input.value = position;
        value.textContent = step ? `${step.samples.toLocaleString("en-US")} (${percent(step)})` : "All budgets";
        value.title = step ? `${step.samples.toLocaleString("en-US")} of ${total.toLocaleString("en-US")} model–item scores` : "Average over budgets from 10% to 100%";
        input.setAttribute("aria-valuetext", step ? `${step.samples} of ${total} samples, ${percent(step)}` : "Average over all budgets");
      },
    };
  }

  function makeCard(scenario, metric, index, onBudgetChange) {
    const info = metricInfo[metric];
    const card = element("figure", "visualization-card");
    card.dataset.metric = metric;
    const caption = element("figcaption");
    const heading = element("h3", "", info.name);
    heading.id = `chart-${index}-${metric}`;
    const subtitle = element("p", "visualization-subtitle");
    caption.append(heading, subtitle);
    const svg = svgElement("svg", { class: "visualization-chart", role: "img", "aria-labelledby": heading.id });
    const empty = element("p", "chart-empty");
    const counts = element("div", "outcome-counts");
    card.append(caption, svg, empty, counts);
    const slider = budgets[scenario.key] ? budgetSlider(scenario, metric, onBudgetChange) : null;
    if (slider) card.append(slider.node);

    function update() {
      const comparison = comparisonFor(scenario.key, metric);
      const available = comparison.baseline !== null && comparison.total > 0;
      subtitle.textContent = `${info.unit} · ${info.direction} · Random: ${number(comparison.baseline)}`;
      svg.toggleAttribute("hidden", !available);
      empty.hidden = available;
      empty.textContent = comparison.baseline === null ? "Random baseline unavailable; methods cannot be compared." : "No finite method scores for this objective.";
      if (available) {
        const width = chartData.get(svg)?.width || 460;
        chartData.set(svg, { comparison, metric, width });
        drawChart(svg, comparison, metric, width);
      }
      counts.replaceChildren();
      for (const [key, label] of [["worse", "Worse"], ["tied", "Tied"], ["better", "Better"]]) {
        const count = comparison[key].length;
        if (key === "tied" && !count) continue;
        const countNode = element("span", `count-${key}`);
        const percent = comparison.total ? Math.round(100 * count / comparison.total) : 0;
        countNode.title = `${count} of ${comparison.total} methods (${percent}%) ${key === "tied" ? "tied with" : `${key} than`} random`;
        countNode.append(element("strong", "", count), element("span", "", label));
        counts.append(countNode);
      }
      slider?.sync();
    }
    update();
    observer?.observe(svg);
    return { node: card, update };
  }

  function render() {
    observer?.disconnect();
    const selected = scenarios.filter(scenario => groupSelect.value === "all" || scenario.group === groupSelect.value);
    const selectedMetrics = objectiveSelect.value === "all" ? metrics : [objectiveSelect.value];
    const sections = selected.map((scenario, index) => {
      const section = element("section", "scenario-section");
      section.dataset.scenario = scenario.key;
      const title = element("h2", "", scenario.label);
      title.id = `scenario-${index}`;
      section.setAttribute("aria-labelledby", title.id);
      const heading = element("div", "scenario-heading");
      heading.append(title);
      const grid = element("div", "visualization-grid");
      // One budget per scenario: moving any slider updates all of its objectives.
      const cards = selectedMetrics.map(metric => makeCard(scenario, metric, index, position => {
        budgetPosition.set(scenario.key, position);
        cards.forEach(card => card.update());
      }));
      grid.append(...cards.map(card => card.node));
      section.append(heading, grid);
      return section;
    });
    document.getElementById("scenario-visualizations").replaceChildren(...sections);
    status.textContent = `${selected.length} scenarios displayed.`;
  }

  function updateFilters() {
    render();
    const url = new URL(window.location.href);
    for (const [key, value] of [["group", groupSelect.value], ["objective", objectiveSelect.value]]) {
      if (value === "all") url.searchParams.delete(key);
      else url.searchParams.set(key, value);
    }
    try { window.history.replaceState(null, "", url); } catch { /* File previews may restrict history. */ }
  }
  groupSelect.addEventListener("change", updateFilters);
  objectiveSelect.addEventListener("change", updateFilters);
  render();
})();
