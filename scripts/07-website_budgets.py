"""Export per-budget results for the website's visualizations.

Reads computed/01-results_raw.jsonl (too large to serve) and writes computed/07-results_budgets.json.
website/run.py runs this automatically when the output is missing or outdated.
"""

import collections
import json
import math
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)) + "/../")

METRICS = ["mae_item", "mae_model", "corr_tau", "corr_wtau"]
# At 100% every method has seen all the data and differences from random are mostly
# numerical residue (<0.001), which a better/worse chart would misreport as wins.
MAX_BUDGET = 0.95

values = collections.defaultdict(list)
fractions = set()
methods = {}  # insertion-ordered set
scenarios = {}
with open("computed/01-results_raw.jsonl") as f:
    for line in f:
        row = json.loads(line)
        if row["budget_frac"] > MAX_BUDGET:
            continue
        fraction = round(row["budget_frac"], 6)
        fractions.add(fraction)
        methods[row["method"]] = None
        scenarios[row["scenario"]] = None
        for metric in METRICS:
            if row[metric] is not None and math.isfinite(row[metric]):
                values[row["method"], row["scenario"], fraction, metric].append(row[metric])


def mean(xs):
    return round(sum(xs) / len(xs), 5) if xs else None


fractions = sorted(fractions)
out = {
    "budgets": fractions,
    # scenario -> method -> one {metric: mean} per budget, in the same order as `budgets`
    "scenarios": {
        scenario: {
            method: [{metric: mean(values[method, scenario, b, metric]) for metric in METRICS} for b in fractions]
            for method in methods
        }
        for scenario in scenarios
    },
}
for scenario, results in out["scenarios"].items():
    assert all(r[m] is not None for r in results["Random (uniform)"] for m in METRICS), f"no baseline for {scenario}"

# write to a temporary file first so that an interrupted run never leaves a partial result
with open("computed/07-results_budgets.json.tmp", "w") as f:
    json.dump(out, f, allow_nan=False, separators=(",", ":"))
os.replace("computed/07-results_budgets.json.tmp", "computed/07-results_budgets.json")
