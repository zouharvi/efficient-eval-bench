import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
sys.path.insert(0, str(HERE.parent))
from common import write_json

# orig/README.md, "Usage" MT table (MetricX-23, avg over 9 WMT23 sets and 10 subset sizes); rows added in 3e18ad4
README_CORR = {"metric_var": 0.938, "metric_avg": 0.929, "metric_cons": 0.942}
README_CLUSTERS = {"metric_var": 3.22, "metric_avg": 3.16, "metric_cons": 3.24}
# orig/README.md "Advanced Usage": wmt23/en-zh, metric_var, eval_subset_correlation(data_new[:23], data_full)
README_EXAMPLE = 0.8714285714285712
# printed values are rounded to 0.1pp; the data snapshot (statmt wmt26 vs googleapis Jan 2025) and loader changed since
ENV_TOL = 0.005
# selection is deterministic and both sides call the same functions, so any difference is a wrapper/plumbing bug
TOL = 1e-6
N_DATASETS = 9

orig = json.loads((WORK / "orig.json").read_text())
ours = json.loads((WORK / "ours.json").read_text())
methods = list(README_CORR)


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 1.0


def diff_rows(o_rows, u_rows):
    out = []
    for o, u in zip(o_rows, u_rows):
        out.append({
            "k_orig": o["k"],
            "k_ours": len(u["items"]),
            "jaccard": jaccard(o["items"], u["items"]),
            "max_abs_mean_diff": max(abs(o["means"][m] - u["means"][m]) for m in o["means"]),
            "d_spearman": abs(o["spearman"] - u["spearman"]),
            "d_kendall": abs(o["kendall"] - u["kendall"]) if np.isfinite(u["kendall"]) else None,
            "d_mae": abs(o["mae"] - u["mae"]),
            "same_items_all_models": u["same_items_all_models"],
        })
    return out


def summarize(rows):
    dk = [r["d_kendall"] for r in rows if r["d_kendall"] is not None]
    s = {
        "min_jaccard": min(r["jaccard"] for r in rows),
        "max_abs_mean_diff": max(r["max_abs_mean_diff"] for r in rows),
        "max_d_spearman": max(r["d_spearman"] for r in rows),
        "max_d_kendall": max(dk) if dk else None,
        "max_d_mae": max(r["d_mae"] for r in rows),
        "k_equal": all(r["k_orig"] == r["k_ours"] for r in rows),
        "same_items_all_models": all(r["same_items_all_models"] for r in rows),
    }
    s["match"] = s["min_jaccard"] == 1.0 and s["k_equal"] and s["max_abs_mean_diff"] <= TOL and s["max_d_spearman"] <= TOL and s["max_d_mae"] <= TOL and (s["max_d_kendall"] or 0) <= TOL
    return s


loaded = orig["loaded"]
errors = {n: r for n, r in orig["wmt"].items() if "error" in r or any("error" in v for v in r.get("methods", {}).values())}

component, headline = {}, {}
for method in methods:
    ok = [n for n in loaded if "props" in orig["wmt"][n]["methods"].get(method, {})]
    rows = []
    for n in ok:
        rows += diff_rows(orig["wmt"][n]["methods"][method]["props"], ours["wmt"][n][method]["rows"])
    component[method] = summarize(rows) if rows else {"match": False}
    o_cor = float(np.mean([p["spearman"] for n in ok for p in orig["wmt"][n]["methods"][method]["props"]])) if ok else None
    u_cor = float(np.mean([r["spearman"] for n in ok for r in ours["wmt"][n][method]["rows"]])) if ok else None
    o_clu = float(np.mean([p["clusters"] for n in ok for p in orig["wmt"][n]["methods"][method]["props"]])) if ok else None
    o_ken = float(np.mean([p["kendall"] for n in ok for p in orig["wmt"][n]["methods"][method]["props"]])) if ok else None
    u_ken = float(np.mean([r["kendall"] for n in ok for r in ours["wmt"][n][method]["rows"]])) if ok else None
    headline[method] = {
        "n_datasets": len(ok),
        "readme_corr": README_CORR[method],
        "orig_spearman": o_cor,
        "ours_spearman": u_cor,
        "env_ok": len(ok) == N_DATASETS and o_cor is not None and abs(o_cor - README_CORR[method]) <= ENV_TOL,
        "match_method": o_cor is not None and abs(u_cor - o_cor) <= TOL,
        "ours_vs_readme": abs(u_cor - README_CORR[method]) if u_cor is not None else None,
        "readme_clusters": README_CLUSTERS[method],
        "orig_clusters": o_clu,
        "orig_kendall": o_ken,
        "ours_kendall": u_ken,
    }

synth = {}
for method in methods:
    rows = []
    for key in orig["synth"]:
        rows += diff_rows(orig["synth"][key][method], ours["synth"][key][method]["rows"])
    synth[method] = summarize(rows)

example = orig["wmt"].get("wmt23/en-zh", {}).get("readme_example_top23_spearman")
env_ok = all(h["env_ok"] for h in headline.values())
match_component = all(c["match"] for c in component.values())
match_synth = all(s["match"] for s in synth.values())
match_method = all(h["match_method"] for h in headline.values())
if not loaded:
    status = "blocked"
elif match_component and match_synth and match_method:
    status = "reproduced" if env_ok else "partial"
else:
    status = "mismatch"

write_json(HERE / "result.json", {
    "method": "subset2evaluate", "status": status,
    "env_ok": env_ok, "match_component": match_component, "match_synth": match_synth, "match_method": match_method,
    "env_tol": ENV_TOL, "tol": TOL,
    "datasets": {n: {k: v for k, v in r.items() if k != "methods"} for n, r in orig["wmt"].items()},
    "errors": errors,
    "headline": headline, "component": component, "synth": synth,
    "readme_example": {"printed": README_EXAMPLE, "orig": example},
    "same_code_installed_vs_orig": ours["same_code"],
    "installed_subset2evaluate": ours["installed_subset2evaluate"],
    "seconds": {
        "orig": {n: {m: v.get("seconds") for m, v in r.get("methods", {}).items()} for n, r in orig["wmt"].items()},
        "ours": {n: {m: v["seconds"] for m, v in r.items()} for n, r in ours["wmt"].items()},
    },
})

f = lambda x: "n/a" if x is None else f"{x:.4f}"
lines = [
    f"# subset2evaluate: {status}",
    "",
    f"env_ok={env_ok} (original reproduces README MT table correlation within {ENV_TOL} on {N_DATASETS} datasets), "
    f"match_component={match_component}, match_synth={match_synth}, match_method={match_method} (tol {TOL})",
    f"installed subset2evaluate {ours['installed_subset2evaluate']['version']}; same code as orig: {all(ours['same_code'].values())} {ours['same_code']}",
    f"datasets: {', '.join(loaded)}",
    "",
    "| method | README corr | orig spearman | ours spearman | README clusters | orig clusters | orig kendall | ours kendall | min jaccard (wmt) | min jaccard (synth) | max |mean diff| |",
    "|---|---|---|---|---|---|---|---|---|---|---|",
]
for m in methods:
    h, c, s = headline[m], component[m], synth[m]
    lines.append(
        f"| {m} | {h['readme_corr']:.3f} | {f(h['orig_spearman'])} | {f(h['ours_spearman'])} | {h['readme_clusters']:.2f} | {f(h['orig_clusters'])} | "
        f"{f(h['orig_kendall'])} | {f(h['ours_kendall'])} | {f(c.get('min_jaccard'))} | {f(s['min_jaccard'])} | {f(c.get('max_abs_mean_diff'))} |"
    )
lines += ["", f"README example (wmt23/en-zh, metric_var, top 23): printed {README_EXAMPLE:.4f}, orig {f(example)}"]
if errors:
    lines += ["", "errors: " + ", ".join(errors)]
(HERE / "report.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
