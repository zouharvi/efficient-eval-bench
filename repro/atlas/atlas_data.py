import csv
import re
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ORIG = HERE / "orig"
WORK = HERE / "work"
BENCHMARKS = ["arc", "gsm8k", "hellaswag", "truthfulqa", "winogrande"]
SES = ["0.1", "0.2", "0.3"]
FIXED_K = 30  # = min_items in orig/scripts/03_atlas_cat.r:376; se 0.2/0.3 runs mostly stop there


def extract():
    if not (WORK / "data").exists():
        with zipfile.ZipFile(ORIG / "data" / "data.zip") as z:
            z.extractall(WORK)
    for b in BENCHMARKS:
        out = WORK / "sel" / b
        if not out.exists():
            with zipfile.ZipFile(ORIG / b / f"atlas_{b}_random" / "selected_items.zip") as z:
                z.extractall(out)


def read_matrix(path: Path, drop=("avg_score",)):
    names, rows = [], []
    with open(path) as f:
        header = f.readline().rstrip("\n").split(",")[1:]
        keep = [i for i, c in enumerate(header) if c not in drop]
        for line in f:
            parts = line.rstrip("\n").split(",")
            names.append(parts[0])
            vals = parts[1:]
            rows.append([float(vals[i]) if vals[i] not in ("", "NA") else np.nan for i in keep])
    return names, [header[i] for i in keep], np.array(rows, dtype=float)


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def item_params(b: str):
    rows = read_csv(ORIG / b / "irt_item_parameters_combined.csv")
    ids = [r["X"] for r in rows]
    a = np.array([float(r["a1"]) for r in rows])
    d = np.array([float(r["d"]) for r in rows])
    g = np.array([float(r["g"]) for r in rows])
    u = np.array([float(r["u"]) for r in rows])
    # orig/scripts/03_atlas_cat.r:80-89, a1 is used with its sign
    return ids, a, -d / a, g, u


def safe_name(name: str) -> str:
    # orig/scripts/04_pirt_accuracy.r:163
    return re.sub(r'[/\\:*?"<>|\s]', "_", name)


def load(b: str):
    names, cols, R = read_matrix(WORK / "data" / f"gaussian_sampled_{b}_response_matrix_test.csv")
    ids, a, bb, c, u = item_params(b)
    col_of = {c_: j for j, c_ in enumerate(cols)}
    # item bank ids are "X<col>" (03_atlas_cat.r:124-128)
    pos = np.array([col_of[i[1:] if i.startswith("X") else i] for i in ids])
    actual = {r["model"]: float(r["actual_accuracy"]) for r in read_csv(ORIG / b / "actual_accuracy.csv")}
    return {"names": names, "cols": cols, "R": R, "ids": ids, "a": a, "b": bb, "c": c, "u": u, "pos": pos, "actual": actual}


def released_selection(b: str, se: str, name: str, ids_index: dict):
    f = WORK / "sel" / b / f"selected_items_{se}" / f"{safe_name(name)}_items.csv"
    if not f.exists():
        return None
    rows = read_csv(f)
    return {
        "items": [ids_index[r["item_id"]] for r in rows],
        "score": [float(r["score"]) for r in rows],
        "theta": [float(r["theta"]) for r in rows],
        "se": [float(r["se"]) for r in rows],
    }


def released_summary() -> dict:
    out = {}
    for r in read_csv(ORIG / "summary_pirt_mae_sd_se.csv"):
        m = re.fullmatch(r"(\w+)/pirt_vs_actual_se_([0-9.]+)\.csv", r["filename"])
        if m:
            out.setdefault(m.group(1), {})[m.group(2)] = {"mae": float(r["mae"]), "n_subset_items": float(r["n_subset_items"])}
    return out
