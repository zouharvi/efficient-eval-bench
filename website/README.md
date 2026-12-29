# Efficient Eval Bench website

A static website for exploring benchmark scores for Efficient Eval Bench.

## Local preview

To preview it, run this from the repository root:

```sh
python3 website/run.py --port 8000
```

Open [http://localhost:8000/website/](http://localhost:8000/website/).

The site loads `computed/01-results_all.toml` directly. The sample-budget sliders
load `computed/07-results_budgets.json`. `run.py` builds that file from
`computed/01-results_raw.jsonl` when it is missing or outdated.

## Editing

- `run.py`: local preview server
- `index.html`: page text and layout
- `style.css`: colours, fonts, and spacing
- `app.js`: loading, sorting, and scenario selection
- `results-view.js`: scenario averaging, appendix color scales, comparisons, and histogram bins
- `scenarios.js`: scenario names and descriptions
- `results-parser.js`: reads the results TOML
- `visualizations.html`, `visualizations.css`, `visualizations.js`: chart layout and interactions

Keep scenario descriptions in sync with `efficient_eval_bench/data/__init__.py`.

## Hosting

Serve `website/` alongside `computed/01-results_all.toml` and
`computed/07-results_budgets.json`, keeping the same
directory structure as the repository. `run.py` is for local preview only; before
publishing, run it once or run `python3 scripts/07-website_budgets.py` to update the slider data.

## Table behaviour

All methods are displayed. Select a column heading to sort; Random (uniform)
stays in the sorted table and is marked with bold text and borders.

The base scenario is selected by default. “All scenarios averaged” takes an
unweighted arithmetic mean of finite reported values for each method and metric.


## Visualizations

Each scenario has four objective histograms, arranged in one row  Scenario-group and objective
filters can be used for viewing. Each finite non-baseline method contributes one observation per scenario and objective.

Scenarios listed in `scripts/07-website_budgets.py` also have a samples slider
(10–90% of all model–item scores). It starts at the average over all budgets and is
shared by the scenario's four objectives. The 100% budget is left out because the
remaining differences from random there are mostly numerical residue.
