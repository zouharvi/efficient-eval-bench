import os
import pickle
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
DATASETS_DIR = HERE / "orig" / "datasets"

SMOKE = os.environ.get("SMOKE") == "1"
# main_results/run_bai_experiments.py:62-66 (mmlu_20 is in datasets/ but not in the experiments)
DATASETS = ["commonsense", "mmlu", "bbh"] if SMOKE else [
    "arc_challenge", "bbh", "commonsense", "gpqa", "gsm", "ifeval",
    "legalbench", "math", "med_qa", "mmlu", "mmlu_pro",
    "musr", "narrative_qa", "natural_qa", "wmt_14",
]
# budget percentages of Table 2
FRACS = [0.08, 0.12, 0.16, 0.20, 0.25, 0.30, 0.35]
K_RUNS = 50 if SMOKE else int(os.environ.get("SYRS_K", 1000))
N_OURS = 20 if SMOKE else int(os.environ.get("SYRS_OURS_RUNS", 1000))
N_PAIRED = 10 if SMOKE else int(os.environ.get("SYRS_PAIRED", 200))
N_SORTED = 10 if SMOKE else int(os.environ.get("SYRS_SORTED", 200))


class _NumpyOnly(pickle.Unpickler):
    # the pickles are untrusted; they hold one ndarray
    ALLOWED = {
        ("numpy._core.multiarray", "_reconstruct"), ("numpy.core.multiarray", "_reconstruct"),
        ("numpy", "ndarray"), ("numpy", "dtype"),
    }

    def find_class(self, module, name):
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f"blocked {module}.{name}")
        if name == "_reconstruct":
            return np.ndarray.__reduce__(np.zeros(1))[0]
        return getattr(np, name)


def load_matrix(ds):
    with (DATASETS_DIR / ds / "model_accuracies_filtered.pkl").open("rb") as f:
        a = _NumpyOnly(f).load()
    assert isinstance(a, np.ndarray) and a.ndim == 2
    return a


def budgets_for(n_models, n_questions):
    # run_bai_experiments.py:210-225
    out = []
    for f in FRACS:
        b = max(n_models, (int(f * n_models * n_questions) // n_models) * n_models)
        if b not in [x for _, x in out]:
            out.append((f, b))
    return out
