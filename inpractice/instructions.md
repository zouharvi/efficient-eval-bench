# In Practice Analysis: ICML and ACL 2026

## Scope

- Screen every accepted ICML 2026 main-conference paper and every ACL 2026 main-conference long/short paper. For now, exclude Findings, workshops, demonstrations, and other Anthology venues.
- Use official conference/proceedings catalogs, deduplicate by paper URL/ID, and read PDFs including appendices.
- Retain every in-scope paper. Papers with original empirical evaluations, including theory/survey papers with their own experiments, receive an evaluation tag. Theory-only papers and other papers without original evaluations receive `NA`.
- Write `icml2026_full.toml` and `acl2026_full.toml` in this directory.

## Tagging

First establish whether the paper has an original empirical evaluation, including numerical simulations or human assessments. If not, assign **`NA`**, explain why, set `methods = []`, and set `eval_size = "Not applicable: no original empirical evaluation."` A survey of reported evaluation practices or a plot calculated solely from theoretical bounds is not itself an empirical model-performance evaluation. An original quantitative audit of model-generated annotations does count, including within a survey paper.

For papers with evaluations, inspect different benchmarks, human studies, and appendix experiments. Assign exactly one tag, in this priority order:

1. **`efficient eval`**: if even one evaluation anywhere in the paper uses a qualifying efficient-evaluation method, assign the paper **only** `efficient eval`. Other evaluations using random sampling, synsem sampling, or full sets do not add another tag or change this assignment. Count the paper only in the efficient-eval total, and list every qualifying method using its reported name.
2. **`random`**: no qualifying efficient method is identified, but any evaluation uses random subsampling.
3. **`synsem sampling`**: neither above applies and evaluation samples are explicitly selected using syntactic or semantic features, such as sentence length, topic, or semantic similarity. Describe the actual selection rule. This is never an uncertainty fallback.
4. **`full set`**: evaluations are performed and none of the other three methods is established. Use this as the study's default assumption even when coverage or an unspecified subset's selection rule is not reported. State explicitly in `evidence_note` when full-set coverage is assumed rather than reported.

## Additional Notes

Efficient evaluation means an explicit method for reducing evaluation effort through informed selection, adaptive testing/stopping, or evaluation-budget allocation. Systematic nonrandom subsampling with an explicit efficiency purpose and a full-evaluation agreement check also qualifies; name the actual method without implying it is adaptive. Ordinary sentence-length filtering, semantic selection, convenience subsets, and diagnostic subgroups do **not** qualify. If the main paper calls sampling random, treat that sampling method as random even when appendices describe balancing or filtering; assign the paper `random` only if no evaluation uses a qualifying efficient method.

Do not confuse training-data selection, calibration samples, ordinary response decoding, or faster inference with efficient evaluation. Purpose-built sampling estimators of model-performance/risk probabilities can qualify, including importance sampling of outputs to reduce estimation cost. If a qualifying method is proposed/studied rather than independently adopted, explain that in the evidence note.

Check appendices and linked evaluation code for selection evidence. When evaluations are present but the selection rule remains unclear, assign `full set` by assumption; do not describe that assumption as verified exhaustive coverage. Convenience subsets or unspecified diagnostic samples do not establish `synsem sampling`. Use `NA` only when no original evaluation is present; uncertainty about selection is not grounds for `NA`. Create `pending.toml` only when eligibility or source access remains unresolved; omit it when empty.

## Output

Use one TOML record per paper, with only these fields:

```toml
[[papers]]
title = "..."
url = "..."
tag = "full set"
methods = []
evidence_note = "Concise evidence with PDF page/section references and source links."
eval_size = "Reported sizes by benchmark or human study; otherwise Not reported."
```

`methods` lists qualifying efficient-evaluation methods; otherwise use `[]`. Keep evaluation sizes in one concise paper-level string. Do not create per-evaluation records or extra classification/status fields.

## Checks

Validate TOML syntax, unique papers, the five allowed tags, and supporting evidence. Ensure any qualifying method triggers `efficient eval`, regardless of other evaluations. Summarize all five tags; exclude `NA` when computing proportions specifically among papers with evaluations.
