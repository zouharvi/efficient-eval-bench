# Efficient Eval Bench website

A static website for exploring benchmark scores for Efficient Eval Bench.

## Local preview

To preview it, run this from the repository root:

```sh
python3 website/run.py --port 8000
```

Open [http://localhost:8000/website/](http://localhost:8000/website/).

The site loads `computed/01-results_all.toml` directly. The visualizations
load `computed/07-results_budgets.json`. `run.py` builds that file from
`computed/01-results_raw.jsonl` when it is missing or outdated.

## Editing

- `run.py`: local preview server
- `index.html`: page text and layout
- `style.css`: colours, fonts, and spacing
- `app.js`: loading, sorting, and scenario selection
- `results-view.js`: scenario averaging, appendix color scales, and density curves
- `scenarios.js`: scenario names and descriptions
- `results-parser.js`: reads the results TOML
- `visualizations.html`, `visualizations.css`, `visualizations.js`: chart layout and interactions

When publishing changed scripts or styles, increase the `?v=` number in both HTML files so
browsers do not mix old and new files.

Keep scenario descriptions in sync with `efficient_eval_bench/data/__init__.py`.

## Hosting

Serve `website/` alongside `computed/01-results_all.toml` and
`computed/07-results_budgets.json`, keeping the same
directory structure as the repository. `run.py` is for local preview only; before
publishing, run it once or run `python3 scripts/07-website_budgets.py` to update the visualization data.

## Table behaviour

All methods are displayed. Select a column heading to sort; Random (uniform)
stays in the sorted table and is marked in bold.

The base scenario is selected by default. “All scenarios” takes an
unweighted arithmetic mean of finite reported values for each method and metric.


## Visualizations

One row per scenario, one half-violin per objective, in the style of `scripts/03-dist_global.py`:
the distribution of method scores, split at Random (uniform). Axes are absolute, shared by
all scenarios, and oriented so that better is always to the right. Their limits are in
`visualizations.js`. Hover to see individual methods.

The samples slider sets the budget (10–90% of all model–item scores) for every chart. The
100% budget is left out because the remaining differences from random there are mostly
numerical residue.
