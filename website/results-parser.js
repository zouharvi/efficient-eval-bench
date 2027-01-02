/* Parser for the runner's numeric TOML tables, not a general-purpose TOML parser.
   Unsupported syntax fails explicitly rather than producing partial results. */
(() => {
  "use strict";
  const METRICS = ["corr_tau", "corr_wtau", "mae_model", "mae_item"];
  const BASELINE = "Random (uniform)";
  const key = '(?:"(?:[^"\\\\]|\\\\.)*"|[A-Za-z0-9_-]+)';
  const header = new RegExp(`^\\[\\s*(${key})\\s*\\.\\s*(${key})\\s*\\]\\s*(?:#.*)?$`);
  const assignment = /^([A-Za-z0-9_-]+)\s*=\s*([^#]+?)(?:\s*#.*)?$/;
  const number = /^[+-]?(?:\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|inf|nan)$/;
  const decode = value => value.startsWith('"') ? JSON.parse(value) : value;

  function parseScalar(raw, fail) {
    const value = raw.trim().replace(/(?<=\d)_(?=\d)/g, "");
    if (!number.test(value)) fail();
    const numeric = Number(value);
    return Number.isFinite(numeric) ? numeric : null;
  }

  function parseArray(raw, fail) {
    const trimmed = raw.trim();
    if (!trimmed.startsWith("[") || !trimmed.endsWith("]")) fail();
    const inner = trimmed.slice(1, -1).trim();
    if (!inner) return [];
    const body = inner.endsWith(",") ? inner.slice(0, -1) : inner;
    if (!body.trim()) fail();
    return body.split(",").map(item => parseScalar(item, fail));
  }

  function validateResults(results) {
    if (!results[BASELINE]?.base) throw new Error("Results are missing the uniform baseline or base scenario.");
    for (const scenarios of Object.values(results)) {
      for (const values of Object.values(scenarios)) {
        for (const metric of METRICS) {
          if (!Object.hasOwn(values, metric)) throw new Error(`Results are missing ${metric}.`);
        }
      }
    }
  }

  function parseResultsToml(text) {
    const results = Object.create(null);
    let current;
    for (const [index, raw] of text.replace(/^\uFEFF/, "").split(/\r?\n/).entries()) {
      const line = raw.trim();
      if (!line || line.startsWith("#")) continue;
      const fail = () => { throw new Error(`Unsupported or invalid results TOML at line ${index + 1}`); };
      const table = header.exec(line);
      if (table) {
        const method = decode(table[1]);
        const scenario = decode(table[2]);
        if (!results[method]) results[method] = Object.create(null);
        if (Object.hasOwn(results[method], scenario)) fail();
        current = results[method][scenario] = Object.create(null);
        continue;
      }
      const match = assignment.exec(line);
      if (!match || !current) fail();
      const name = match[1];
      if (Object.hasOwn(current, name)) fail();
      current[name] = parseScalar(match[2], fail);
    }
    validateResults(results);
    return results;
  }

  function parseBudgetsToml(text) {
    const results = Object.create(null);
    let budgets;
    let current;
    let seenKeys;
    for (const [index, raw] of text.replace(/^\uFEFF/, "").split(/\r?\n/).entries()) {
      const line = raw.trim();
      if (!line || line.startsWith("#")) continue;
      const fail = () => { throw new Error(`Unsupported or invalid budgets TOML at line ${index + 1}`); };
      const table = header.exec(line);
      if (table) {
        if (!budgets) fail();
        const method = decode(table[1]);
        const scenario = decode(table[2]);
        if (!results[method]) results[method] = Object.create(null);
        if (Object.hasOwn(results[method], scenario)) fail();
        current = results[method][scenario] = Object.create(null);
        seenKeys = new Set();
        continue;
      }
      const match = assignment.exec(line);
      if (!match) fail();
      const [, name, rhs] = match;
      if (!current) {
        if (name !== "budgets" || budgets) fail();
        budgets = parseArray(rhs, fail);
        if (!budgets.length || budgets.some(v => v === null || !(v > 0 && v <= 1))) fail();
        continue;
      }
      if (seenKeys.has(name)) fail();
      seenKeys.add(name);
      if (!METRICS.includes(name)) {
        if (rhs.trim().startsWith("[")) parseArray(rhs, fail);
        else parseScalar(rhs, fail);
        continue;
      }
      const values = parseArray(rhs, fail);
      if (values.length !== budgets.length) fail();
      current[name] = values;
    }
    if (!budgets?.length) throw new Error("Results are missing evaluation budgets.");
    validateResults(results);
    for (const [scenario, values] of Object.entries(results[BASELINE])) {
      for (const metric of METRICS) {
        if (!values[metric].every(Number.isFinite)) {
          throw new Error(`${BASELINE} is missing values for ${scenario} (${metric}).`);
        }
      }
    }
    return { budgets, results };
  }

  globalThis.parseResultsToml = parseResultsToml;
  globalThis.parseBudgetsToml = parseBudgetsToml;
})();
