# Reproductions

Checks that each re-implemented method in `efficient_eval_bench/methods` behaves like the original.

- `differential`: original code exists, run it and ours on the same input and compare.
- `headline`: no code, reproduce one number from the paper's main table with our implementation.

Progress is tracked in `STATUS.toml`.

## Running on EC2

Requirements: `git`, `git-lfs`, and an active Python environment where this repo already works (nothing is installed).
`PYTHON=/path/to/python` overrides which interpreter is used.
`REPRO_PIN=1` lets a method's `setup.sh` build `<method>/orig_venv` with the original repo's pinned versions (needs network); the original side then runs there, ours stays in the active environment.

```bash
tmux new -s repro
source <your-env>/bin/activate
bash repro/run_all.sh                    # every method with a run.sh
bash repro/run_all.sh tiny_benchmarks    # a single method
```

Each method gets its own clone of the original repo (`<method>/orig/`, commit in `<method>/orig.commit`). Setup fails early if a needed module is missing from the active environment.
Logs go to `repro/logs/<method>.log`. A failing method is marked as failed and the batch continues.

Copy back for review:

```bash
rsync -av --include='*/' --include='result.json' --include='report.md' --include='*.log' --exclude='*' ec2:path/to/repo/repro/ repro/
```

## Rules

- Our implementation is imported, never edited, from `repro/`. Fixes happen in `efficient_eval_bench/methods` as separate commits referencing the report.
- No interactive steps, fixed seeds, every number written to `result.json`.
- If the original code or data cannot be obtained or run, the status is `blocked` with the reason.

## Adding a method

Create `repro/<method>/` with `setup.sh` (clone, data, `require_modules` check) and `run.sh` (runs everything, writes `result.json` and `report.md`). `tiny_benchmarks/` is the reference.
