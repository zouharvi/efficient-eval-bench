"""Generate and upload the EfficientEvalBench synthetic dataset to Hugging Face."""

import argparse
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import datasets
from huggingface_hub import HfApi
from huggingface_hub.errors import RepositoryNotFoundError

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from efficient_eval_bench.data import _DATA

SCENARIO_DESCRIPTIONS: dict[str, str] = {
    "base": "16 models x 500 items; continuous scores on [0, 1] with automated metric noise sigma = 0.05.",
    "4 models": "4 models x 500 items; continuous scores on [0, 1] with automated metric noise sigma = 0.05.",
    "64 models": "64 models x 500 items; continuous scores on [0, 1] with automated metric noise sigma = 0.05.",
    "256 models": "256 models x 500 items; continuous scores on [0, 1] with automated metric noise sigma = 0.05.",
    "Multitask 2": "16 models x 500 items split across 2 subtasks with variance-preserving model specialization.",
    "Multitask 4": "16 models x 500 items split across 4 subtasks with variance-preserving model specialization.",
    "Multitask 8": "16 models x 500 items split across 8 subtasks with variance-preserving model specialization.",
    "Multitask 16": "16 models x 500 items split across 16 subtasks with variance-preserving model specialization.",
    "Model heteroscedasticity 1": "Model-dependent score noise scaled by exp(gamma * z) with gamma = 1 (higher-ability models noisier).",
    "Model heteroscedasticity 2": "Model-dependent score noise scaled by exp(gamma * z) with gamma = 2 (higher-ability models noisier).",
    "Model heteroscedasticity 3": "Model-dependent score noise scaled by exp(gamma * z) with gamma = 4 (higher-ability models noisier).",
    "Item heteroscedasticity 1": "Item-dependent score noise with gamma = 1 (harder items noisier).",
    "Item heteroscedasticity 2": "Item-dependent score noise with gamma = 2 (harder items noisier).",
    "Item heteroscedasticity 3": "Item-dependent score noise with gamma = 4 (harder items noisier).",
    "Metric noise 0.5": "Automated proxy metric noise increased to sigma = 0.5 (vs. 0.05 in base).",
    "Metric noise 1.0": "Automated proxy metric noise increased to sigma = 1.0 (vs. 0.05 in base).",
    "Metric noise 2.0": "Automated proxy metric noise increased to sigma = 2.0 (vs. 0.05 in base).",
    "Annotator strict 1": "Downward observed-score drift growing linearly from 0 to 0.25 over item order.",
    "Annotator strict 2": "Downward observed-score drift growing linearly from 0 to 0.5 over item order.",
    "Annotator strict 3": "Downward observed-score drift growing linearly from 0 to 1.0 over item order.",
    "Annotator inconsistency 1": "Observed annotation noise SD increasing linearly by +0.5 over item order (from 0.05).",
    "Annotator inconsistency 2": "Observed annotation noise SD increasing linearly by +1.0 over item order (from 0.05).",
    "Annotator inconsistency 3": "Observed annotation noise SD increasing linearly by +2.0 over item order (from 0.05).",
    "Annotator replacement 1": "Per-item 0.5% annotator turnover with uncalibrated replacements (bias SD 0.25, noise [0.10, 0.40]).",
    "Annotator replacement 2": "Per-item 2% annotator turnover with uncalibrated replacements (bias SD 0.25, noise [0.10, 0.40]).",
    "Annotator replacement 3": "Per-item 10% annotator turnover with uncalibrated replacements (bias SD 0.25, noise [0.10, 0.40]).",
}


def scenario_to_config_name(scenario: str) -> str:
    return scenario.lower().replace(" ", "_")


def make_features(model_names: list[str], embedding_dim: int) -> datasets.Features:
    return datasets.Features(
        {
            "scenario": datasets.Value("string"),
            "seed": datasets.Value("int64"),
            "item_id": datasets.Value("int64"),
            "cost": datasets.Value("float64"),
            "scores": {m: datasets.Value("float64") for m in model_names},
            "scores_true": {m: datasets.Value("float64") for m in model_names},
            "scores_metrics": {m: {"metric": datasets.Value("float64")} for m in model_names},
            "annotator": datasets.Value("int64"),
            "embedding": datasets.Sequence(datasets.Value("float64"), length=embedding_dim),
        }
    )


PAPER_ABSTRACT = (
    "Efficient evaluation methods promise accurate model score predictions and rankings at a fraction of the full cost, "
    "yet practitioners still largely rely on exhaustive evaluation or random sampling from large benchmarks. "
    "To test whether this skepticism is warranted, we unify published efficient evaluation approaches under a scenario-based framework "
    "and benchmark them across four objectives: item-level score estimation, model-level score estimation, global model ranking, "
    "and top-weighted model ranking. We find that most methods outperform random sampling by only a slim margin. "
    "Worse, they break predictably under realistic evaluation scenarios, such as evaluating only a few models, "
    "presence of heteroscedastic noise, noisy automated metrics, or annotator drift. "
    "By connecting these failure modes to the assumptions of each method, we provide guidelines for when to use efficient evaluation "
    "in practice and which method to choose. We release this reproducible environment as EfficientEvalBench along with a public leaderboard of methods."
)

CITATION_BIBTEX = """\
@misc{zouhar2026efficientevalbench,
  title={When and How does Efficient Benchmarking Fail?},
  author={Vilém Zouhar and Ruchira Dhar and Antonio Purificato and Nishant Balepur and Fabrizio Silvestri and Mrinmaya Sachan},
  year={2026},
}"""


def build_readme(repo_id: str, scenarios: list[str], data_seeds: int) -> str:
    lines: list[str] = ["---", "license: apache-2.0", "configs:"]
    for scenario in scenarios:
        cfg = scenario_to_config_name(scenario)
        lines.append(f"  - config_name: {cfg}")
        if cfg == "base":
            lines.append("    default: true")
        lines.append("    data_files:")
        lines.append("      - split: train")
        lines.append(f"        path: data/{cfg}/train-00000-of-00001.parquet")
    lines.append("---")
    lines.append("")
    lines.append("# EfficientEvalBench")
    lines.append("")
    lines.append("## Abstract")
    lines.append("")
    lines.append(PAPER_ABSTRACT)
    lines.append("")
    lines.append("## Dataset")
    lines.append("")
    lines.append(
        f"EfficientEvalBench comprises {len(scenarios)} controlled synthetic evaluation scenarios "
        f"across {data_seeds} random seeds x 500 items per scenario ({len(scenarios) * data_seeds * 500:,} rows total). "
        "Each item provides ground-truth model scores (`scores_true`), observed evaluation scores (`scores`), "
        "automated proxy metric scores (`scores_metrics`), evaluation cost (`cost`), optional annotator ID (`annotator`), "
        "and a 64-dimensional unit-norm item embedding (`embedding`)."
    )
    lines.append("")
    lines.append("## Usage")
    lines.append("")
    lines.append("```python")
    lines.append("from datasets import load_dataset")
    lines.append("")
    lines.append(f'ds = load_dataset("{repo_id}", "base", split="train")')
    lines.append('rows = [row for row in ds if row["seed"] == 0]  # 500 items for seed 0')
    lines.append('data = [{k: r[k] for k in ("scores", "scores_true", "scores_metrics", "cost", "embedding")} for r in rows]')
    lines.append("```")
    lines.append("")
    lines.append("## Scenarios")
    lines.append("")
    lines.append("| Config (`config_name`) | Description |")
    lines.append("| --- | --- |")
    for scenario in scenarios:
        cfg = scenario_to_config_name(scenario)
        desc = SCENARIO_DESCRIPTIONS.get(scenario, scenario)
        lines.append(f"| `{cfg}` | {desc} |")
    lines.append("")
    lines.append("## Citation")
    lines.append("")
    lines.append("If you use this work, please cite as:")
    lines.append("")
    lines.append("```bibtex")
    lines.append(CITATION_BIBTEX)
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate and upload EfficientEvalBench synthetic scenarios to Hugging Face.")
    parser.add_argument(
        "--repo-id",
        type=str,
        default=None,
        help="Target Hugging Face dataset repository ID (default: '<username>/efficient-eval-bench').",
    )
    parser.add_argument(
        "--public",
        action="store_true",
        help="Create/verify a public repository instead of a private one (defaults to private).",
    )
    parser.add_argument(
        "--data-seeds",
        type=int,
        default=5,
        help="Number of seeds (0..N-1) to generate per scenario (default: 5).",
    )
    parser.add_argument(
        "--readme-only",
        action="store_true",
        help="Upload only README.md without regenerating or re-uploading Parquet files.",
    )
    args = parser.parse_args()

    private = not args.public
    api = HfApi()
    username = str(api.whoami()["name"])
    repo_id = args.repo_id or f"{username}/efficient-eval-bench"

    try:
        existing_info = api.dataset_info(repo_id)
    except RepositoryNotFoundError:
        existing_info = None

    if existing_info is not None and existing_info.private != private:
        raise RuntimeError(
            f"Refusing to upload to {repo_id!r}: existing repo has private={existing_info.private}, expected private={private}."
        )

    staging_dir = Path(tempfile.mkdtemp(prefix="efficient_eval_bench_hf_"))
    try:
        scenarios = list(_DATA.keys())
        if args.readme_only:
            if existing_info is None:
                raise RuntimeError(f"Cannot use --readme-only: dataset repository {repo_id!r} does not exist.")
            assert existing_info.private == private, f"Pre-upload privacy mismatch: {existing_info.private} != {private}"
            readme_path = staging_dir / "README.md"
            readme_path.write_text(
                build_readme(repo_id=repo_id, scenarios=scenarios, data_seeds=args.data_seeds),
                encoding="utf-8",
            )
            commit_info = api.upload_file(
                path_or_fileobj=str(readme_path),
                path_in_repo="README.md",
                repo_id=repo_id,
                repo_type="dataset",
                commit_message="Update EfficientEvalBench dataset card README.md",
            )
            verified_info = api.dataset_info(repo_id)
            assert verified_info.private == private, f"Post-upload privacy mismatch: {verified_info.private} != {private}"
            print(
                f"Uploaded README.md ({readme_path.stat().st_size} bytes) "
                f"to https://huggingface.co/datasets/{repo_id} (private={verified_info.private}, commit={commit_info.oid})"
            )
            return

        total_bytes = 0
        total_rows = 0

        for scenario, generator_fn in _DATA.items():
            cfg = scenario_to_config_name(scenario)
            rows: list[dict[str, Any]] = []
            for seed in range(args.data_seeds):
                data = generator_fn(seed=seed)
                for item_id, item in enumerate(data):
                    scores = {k: float(v) for k, v in item["scores"].items()}
                    raw_true = item.get("scores_true", item["scores"])
                    scores_true = {k: float(v) for k, v in raw_true.items()}
                    scores_metrics = {
                        k: {mk: float(mv) for mk, mv in mv_dict.items()}
                        for k, mv_dict in item["scores_metrics"].items()
                    }
                    annot_val = item.get("annotator")
                    annotator = int(annot_val) if annot_val is not None else None
                    embedding = [float(x) for x in item.get("embedding", [])]
                    rows.append(
                        {
                            "scenario": scenario,
                            "seed": int(seed),
                            "item_id": int(item_id),
                            "cost": float(item["cost"]),
                            "scores": scores,
                            "scores_true": scores_true,
                            "scores_metrics": scores_metrics,
                            "annotator": annotator,
                            "embedding": embedding,
                        }
                    )

            model_names = list(rows[0]["scores"].keys())
            embedding_dim = len(rows[0]["embedding"])
            features = make_features(model_names, embedding_dim)
            ds = datasets.Dataset.from_list(rows, features=features)

            parquet_path = staging_dir / "data" / cfg / "train-00000-of-00001.parquet"
            parquet_path.parent.mkdir(parents=True, exist_ok=True)
            ds.to_parquet(str(parquet_path))

            file_size = parquet_path.stat().st_size
            total_bytes += file_size
            total_rows += len(rows)
            print(f"[{cfg}] {len(rows)} rows -> {file_size / (1024 * 1024):.2f} MB")

        readme_path = staging_dir / "README.md"
        readme_path.write_text(build_readme(repo_id=repo_id, scenarios=scenarios, data_seeds=args.data_seeds), encoding="utf-8")
        total_bytes += readme_path.stat().st_size

        api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
        repo_info = api.dataset_info(repo_id)
        if repo_info.private != private:
            raise RuntimeError(
                f"Repository privacy mismatch for {repo_id!r}: got private={repo_info.private}, expected private={private}."
            )

        commit_info = api.upload_folder(
            folder_path=str(staging_dir),
            repo_id=repo_id,
            repo_type="dataset",
            delete_patterns=["data/**", "README.md"],
            commit_message=f"Upload EfficientEvalBench synthetic dataset ({len(scenarios)} scenarios x {args.data_seeds} seeds)",
        )
        verified_info = api.dataset_info(repo_id)
        assert verified_info.private == private, f"Post-upload privacy mismatch: {verified_info.private} != {private}"

        print(
            f"Uploaded {len(scenarios)} configs ({total_rows:,} rows, {total_bytes / (1024 * 1024):.2f} MB) "
            f"to https://huggingface.co/datasets/{repo_id} (private={verified_info.private}, commit={commit_info.oid})"
        )
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
