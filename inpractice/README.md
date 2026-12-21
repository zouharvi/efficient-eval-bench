# In practice

ICML and ACL 2026 main-conference evaluation practices (snapshot: 2026-12-21). See [instructions.md](instructions.md) for scope and tagging rules.

- [ACL records](acl2026_full.toml) and [ICML records](icml2026_full.toml): paper tags, methods, evidence, and evaluation sizes.
- [scripts/](scripts/): `scan_eval_2026.py` downloads papers; `analyze_eval_2026.py` analyzes them and writes results; `eval_2026_review.json` stores reviewed classifications.

| Tag | ACL | ICML | Total |
|---|---:|---:|---:|
| efficient eval | 7 | 32 | 39 |
| random | 549 | 632 | 1,181 |
| full set | 1,681 | 5,604 | 7,285 |
| synsem sampling | 33 | 41 | 74 |
| NA | 26 | 245 | 271 |
| **Total** | **2,296** | **6,554** | **8,850** |

- **Assumed full-set use:** 7,166 papers received `full set` because they contain evaluations but we did not confirm another sampling method. This follows the default in the tagging instructions; it does not verify that every test item was used.
- **Review process:** automated searches covered all 8,850 full texts.
- **Evaluation sizes:** values marked "automatically extracted size candidates" still need checking against the paper.

Regenerate results from the repository root:

```sh
python3 inpractice/scripts/analyze_eval_2026.py export
python3 inpractice/scripts/analyze_eval_2026.py validate
```
