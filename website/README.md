# Efficient Eval Bench website

A single page for exploring the benchmark results.

To preview it, run this from the repository root:

```sh
python3 -m http.server 8000
```

Open http://localhost:8000/website/.

The page loads `computed/01-results_all.toml` directly. After updating the results,
reload the page to see the changes.

## Editing

- `index.html`: page text and layout
- `style.css`: colours, fonts, and spacing
- `app.js`: loading, sorting, and scenario selection
- `scenarios.js`: scenario names and descriptions
- `results-parser.js`: reads the results TOML

Keep scenario descriptions in sync with `efficient_eval_bench/data/__init__.py`.

## Hosting

Serve `website/` alongside `computed/01-results_all.toml`, keeping the same
directory structure as the repository.

## Table behaviour

All methods are displayed; random sampling stays in the sorted table and is
marked with bold text and borders. Cells have no colour shading.
The page keeps only the title, controls, and table.

The base scenario is selected by default. “All scenarios averaged” is an option
that takes an unweighted arithmetic mean of the finite
reported values for each method and metric. Each named scenario contributes once,
including `base` and `16 models`. Missing values are excluded; score tooltips show
coverage. The download remains the original, unmodified results TOML.

`results-view.js` contains the scenario averaging calculations.
Run its regression checks with:

```sh
node --require ./website/results-view.js website/tests/results-view.test.js
```
