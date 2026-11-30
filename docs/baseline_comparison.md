# Baseline comparison

Testable tickets only; clean builds unless otherwise noted.

| Approach | Suites parsed | Criteria coverage | Mutation score | Avg LLM calls | Avg tokens |
|---|---:|---:|---:|---:|---:|
| one_shot (strict) | 4/10 | 0% | 1/11 (9%) | 1.0 | 1,820.1 |
| one_shot (lenient) | 9/10 | 30% | 2/11 (18%) | 1.0 | 1,820.1 |
| one_shot_fair (strict) | 7/10 | 70% | 2/11 (18%) | 1.0 | 2,078.3 |
| one_shot_fair (lenient) | 9/10 | 80% | 3/11 (27%) | 1.0 | 2,078.3 |
| retry (strict) | 9/10 | 90% | 3/11 (27%) | 3.1 | 7,732 |
| retry (lenient) | 9/10 | 90% | 3/11 (27%) | 3.1 | 7,732 |
| Testwright (full5) | 10/10 | 100% | 11/11 (100%) | 5.9 | 7,403.55 |

On buggy builds, the retry baseline's final suites caught 1 bug, hid 0 bugs by editing a test, and never caught 7 bugs. Testwright reported bugs in 8/8 buggy runs and hid 0 bugs by test edits.

The `one_shot` strict row closely reproduces the existing full5 baseline: 4/10 suites parsed, 0% criteria coverage, and 1/11 mutation score, exactly matching the recorded baseline metrics.
